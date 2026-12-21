//! Macro name resolution as far as expansion needs it: textual `macro_rules!` scoping, `macro` (2.0) items of the
//! blocks around a call, `#[macro_use]`, `#[macro_export]` by crate and name, `$crate` paths through hygiene, builtins
//! by definition. Paths through modules (`a::b::m!` after `pub(crate) use m;`) are approximated by the last segment
//! within the crate, then among the exported macros of its dependencies. The interface is one function so
//! `concorde-resolve` can replace it.

use super::*;
use crate::arena::k;

/// `USE_TREE` (a kind the expander does not otherwise read) and its flags (`crates/concorde-syntax/AST.md`).
pub(super) const USE_TREE: u16 = 6;
const F_GLOB: u32 = 1;
const F_GROUP: u32 = 2;
/// `NAME` (an `extern crate`'s alias).
const NAME: u16 = 38;

/// Visited `USE_TREE` entries in one macro path search, keyed by `(node, tail_and_mode_tag)` with the minimum
/// recursion depth already explored. Recording the minimum depth prevents a branch cut off at `depth >= 8` from
/// poisoning a shallower path to the same `USE_TREE`, and incorporating the rewritten module tail prevents a glob
/// tried for one module segment from poisoning a different module segment.
#[derive(Default)]
struct UseSeen {
    min_depth: concorde_cpu::FxMap<(u32, u64), u8>,
    active: Vec<u32>,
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

/// Extracted `EXTERN_CRATE` / `MOD` / `USE_TREE` entry produced in parallel by `prescan_uses`.
#[derive(Clone, Copy)]
enum UseEntry {
    Extern { cr: u16, anchor: u32, alias: u32, target: u32, macro_use_node: u32 },
    Mod { cr: u16, parent_mod_sym: u32, name: u32 },
    Glob { cr: u16, anchor: u32, mod_sym: u32, node: u32 },
    Renamed { cr: u16, anchor: u32, name: u32, node: u32 },
    Plain { cr: u16, anchor: u32, name: u32, node: u32 },
}

/// A `#[macro_use]` (or `#[macro_use(a, b)]`) `extern crate target;` declaration in a crate.
struct MacroUseExtern {
    node: u32,
    anchor: u32,
    target: u32,
    /// `None` for unfiltered `#[macro_use]`; `Some(names)` for `#[macro_use(name1, name2)]`.
    filter: Option<Vec<u32>>,
}

/// The renaming `use` leaves of the arena's first `upto` nodes: `(crate, new name) -> USE_TREE nodes`.
#[derive(Default)]
pub struct Renames {
    upto: usize,
    /// Monotonic revision incremented whenever `take_use` inserts a new `use` or `extern crate` entry.
    rev: u64,
    map: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// The leaves that import a name as it is (`use proc_macro::{quote, ..}`), by `(crate, name)`.
    plain: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// The glob leaves (`use proc_macro::*;`), by crate.
    globs: concorde_cpu::FxMap<u16, Vec<u32>>,
    /// Scope-anchored indexes for O(1) local resolution: keyed by `(crate, anchor, name)` / `(crate, anchor)` where
    /// `anchor` is the innermost enclosing `E_BLOCK` or `MOD` (`NONE` for crate root).
    scoped_ren: concorde_cpu::FxMap<(u16, u32, u32), Vec<u32>>,
    scoped_plain: concorde_cpu::FxMap<(u16, u32, u32), Vec<u32>>,
    scoped_globs: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// Glob leaves indexed by `(crate, trailing_mod_name_sym)` (`NONE` for crate root) for O(1) qualified-path globs.
    globs_by_mod: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// Declared live `mod <name>` items indexed by `(crate, parent_mod_sym, name)` (`NONE` for crate root).
    submods: concorde_cpu::FxSet<(u16, u32, u32)>,
    /// `E_BLOCK` nodes that directly contain at least one `USE_TREE` (usually empty/tiny so normal functions collapse
    /// directly to their enclosing module anchor).
    block_anchors: concorde_cpu::FxSet<u32>,
    /// `extern crate name as alias;` items: `(crate, alias) -> name` (serde_derive's `extern crate serde as _serde;`
    /// in a `const _` block).
    externs: concorde_cpu::FxMap<(u16, u32), u32>,
    /// All alias symbol names introduced by `use ... as alias;` across loaded crates (for O(1) renamed-derive lookup).
    alias_names: concorde_cpu::FxSet<u32>,
    /// `#[macro_use] extern crate name;` declarations by crate, in declaration order.
    macro_use_externs: concorde_cpu::FxMap<u16, Vec<MacroUseExtern>>,
    /// Found ahead on the pool (`prescan_uses`): the `USE_TREE` and `EXTERN_CRATE` nodes of `upto..ahead`, in order.
    /// They are taken (their dead marks read, their crates found) when the scan reaches them, as if found then.
    ahead: usize,
    cands: Vec<u32>,
    /// Preloaded submodule ranges (`lo..hi`) linked after `upto` had already moved past them (e.g. a `mod name;`
    /// emitted by a macro, or `attr_scan` running before linking finished): indexed on the next `with_renames` call,
    /// once their `#[cfg]` dead marks are finalized.
    relink: Vec<(usize, usize)>,
}

const CACHE_SHARDS: usize = 16;

/// Stack-backed small vector (0 heap allocs up to `N` elements).
struct SmallBuf<T: Copy + Default, const N: usize> {
    stack: [T; N],
    len: usize,
    heap: Option<Vec<T>>,
}

impl<T: Copy + Default, const N: usize> SmallBuf<T, N> {
    fn new() -> Self {
        SmallBuf { stack: [T::default(); N], len: 0, heap: None }
    }

    fn push(&mut self, v: T) {
        if let Some(h) = self.heap.as_mut() {
            h.push(v);
        } else if self.len < N {
            self.stack[self.len] = v;
            self.len += 1;
        } else {
            let mut h = Vec::with_capacity(N * 2);
            h.extend_from_slice(&self.stack);
            h.push(v);
            self.heap = Some(h);
        }
    }

    fn as_slice(&self) -> &[T] {
        self.heap.as_deref().unwrap_or(&self.stack[..self.len])
    }
}

#[inline]
fn segs_to_arr4(segs: &[(u32, u32)]) -> [u32; 4] {
    let mut arr = [0u32; 4];
    for (i, &(s, _)) in segs.iter().enumerate() {
        arr[i] = s;
    }
    arr
}

/// Stack-allocated segment key for qualified path resolution cache (0 heap allocs for paths up to 4 segments).
#[derive(Clone, PartialEq, Eq, Hash)]
enum SegsKey {
    Inline(u8, [u32; 4]),
    Heap(Box<[u32]>),
}

impl SegsKey {
    fn from_segs(segs: &[(u32, u32)]) -> Self {
        if segs.len() <= 4 {
            SegsKey::Inline(segs.len() as u8, segs_to_arr4(segs))
        } else {
            SegsKey::Heap(segs.iter().map(|&(s, _)| s).collect())
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct QualKey {
    own: u16,
    mod_node: u32,
    global: bool,
    dollar: Option<u16>,
    segs: SegsKey,
}

impl QualKey {
    fn new(own: u16, mod_node: u32, global: bool, dollar: Option<u16>, segs: &[(u32, u32)]) -> Self {
        // Cross-crate `$crate::...` paths depend only on the `$crate` crate and path segments, never on the calling
        // crate or module, so every call site across all crates shares one cache entry.
        let (k_own, k_mod) = if dollar.is_some_and(|c| c != own) { (u16::MAX, NONE) } else { (own, mod_node) };
        QualKey { own: k_own, mod_node: k_mod, global, dollar, segs: SegsKey::from_segs(segs) }
    }

    fn shard(&self) -> usize {
        let last = match &self.segs {
            SegsKey::Inline(n, a) => a[(*n as usize).saturating_sub(1)],
            SegsKey::Heap(v) => v.last().copied().unwrap_or(0),
        };
        shard_hash(self.own, self.mod_node, last)
    }
}

#[inline]
fn shard_hash(own: u16, mod_node: u32, sym: u32) -> usize {
    let mut x = (own as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((mod_node as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        .wrapping_add((sym as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
    x ^= x >> 32;
    (x as usize) & (CACHE_SHARDS - 1)
}

#[derive(Default)]
struct CacheShard {
    epoch: (usize, u64),
    bare: concorde_cpu::FxMap<(u16, u32, u32, u32), Option<u32>>,
    imported: concorde_cpu::FxMap<(u16, u32, u32, u32), Option<u32>>,
    qual: concorde_cpu::FxMap<QualKey, Option<u32>>,
}

impl CacheShard {
    fn reset(&mut self, epoch: (usize, u64)) {
        self.epoch = epoch;
        self.bare.clear();
        self.imported.clear();
        self.qual.clear();
    }
}

/// Thread-safe, epoch-versioned sharded memoization cache for macro name resolution.
pub(crate) struct ResolveCache {
    shards: [std::sync::RwLock<CacheShard>; CACHE_SHARDS],
}

impl Default for ResolveCache {
    fn default() -> Self {
        ResolveCache { shards: std::array::from_fn(|_| std::sync::RwLock::new(CacheShard::default())) }
    }
}

impl ResolveCache {
    fn get<T>(&self, shard: usize, epoch: (usize, u64), f: impl FnOnce(&CacheShard) -> Option<T>) -> Option<T> {
        let s = self.shards[shard].read().unwrap_or_else(|e| e.into_inner());
        (s.epoch == epoch).then(|| f(&s)).flatten()
    }

    fn put(&self, shard: usize, epoch: (usize, u64), f: impl FnOnce(&mut CacheShard)) {
        let mut s = self.shards[shard].write().unwrap_or_else(|e| e.into_inner());
        if s.epoch != epoch {
            s.reset(epoch);
        }
        f(&mut s);
    }
}

const MEMO_BARE_SLOTS: usize = 32;
const MEMO_QUAL_SLOTS: usize = 16;

#[derive(Clone, Copy, Default)]
struct BareSlot {
    /// `0` = empty, `1` = bare `resolve_path`, `2` = `resolve_imported`.
    tag: u8,
    own: u16,
    mod_node: u32,
    inner_block: u32,
    sym: u32,
    /// `NONE` encodes `None`; otherwise `Some(val)`.
    val: u32,
}

#[derive(Clone, Copy, Default)]
struct QualSlot {
    /// `0` = empty; `2..=4` = segment count.
    len: u8,
    global: bool,
    own: u16,
    /// `u16::MAX` encodes `None`; otherwise `Some(dollar)`.
    dollar: u16,
    mod_node: u32,
    segs: [u32; 4],
    /// `NONE` encodes `None`; otherwise `Some(val)`.
    val: u32,
}

/// Per-worker memo of the most recent enclosing `E_BLOCK | MOD | FILE` ancestor's resolution context and a small
/// lock-free direct-mapped bare/qualified cache during a read-only parallel resolution batch (`prescan_uses` has
/// already ensured `renames` is caught up).
#[derive(Clone, Copy)]
pub(crate) struct ResolveCtxMemo {
    anchor: u32,
    ctx: ((usize, u64), u16, u32, u32),
    cache_epoch: Option<(usize, u64)>,
    bare: [BareSlot; MEMO_BARE_SLOTS],
    qual: [QualSlot; MEMO_QUAL_SLOTS],
}

impl Default for ResolveCtxMemo {
    fn default() -> Self {
        ResolveCtxMemo {
            anchor: NONE,
            ctx: ((0, 0), 0, NONE, NONE),
            cache_epoch: None,
            bare: [BareSlot::default(); MEMO_BARE_SLOTS],
            qual: [QualSlot::default(); MEMO_QUAL_SLOTS],
        }
    }
}

impl ResolveCtxMemo {
    #[inline]
    fn sync_epoch(&mut self, epoch: (usize, u64)) {
        match self.cache_epoch {
            Some(e) if e == epoch => {}
            None => self.cache_epoch = Some(epoch),
            Some(_) => {
                self.cache_epoch = Some(epoch);
                self.bare = [BareSlot::default(); MEMO_BARE_SLOTS];
                self.qual = [QualSlot::default(); MEMO_QUAL_SLOTS];
            }
        }
    }

    #[inline]
    fn bare_idx(tag: u8, own: u16, mod_node: u32, sym: u32) -> usize {
        let h = sym.wrapping_mul(0x9e37_79b1)
            ^ mod_node.wrapping_mul(0x85eb_ca77)
            ^ (((own as u32) << 8) | tag as u32);
        ((h ^ (h >> 16)) as usize) & (MEMO_BARE_SLOTS - 1)
    }

    #[inline]
    fn get_bare(&mut self, epoch: (usize, u64), tag: u8, key: (u16, u32, u32, u32)) -> Option<Option<u32>> {
        self.sync_epoch(epoch);
        let sl = self.bare[Self::bare_idx(tag, key.0, key.1, key.3)];
        (sl.tag == tag && sl.sym == key.3 && sl.own == key.0 && sl.mod_node == key.1 && sl.inner_block == key.2)
            .then(|| (sl.val != NONE).then_some(sl.val))
    }

    #[inline]
    fn put_bare(&mut self, tag: u8, key: (u16, u32, u32, u32), val: Option<u32>) {
        let idx = Self::bare_idx(tag, key.0, key.1, key.3);
        self.bare[idx] = BareSlot {
            tag,
            own: key.0,
            mod_node: key.1,
            inner_block: key.2,
            sym: key.3,
            val: val.unwrap_or(NONE),
        };
    }

    #[inline]
    fn qual_idx(own: u16, mod_node: u32, dollar: u16, last: u32) -> usize {
        let h = last.wrapping_mul(0x9e37_79b1)
            ^ mod_node.wrapping_mul(0x85eb_ca77)
            ^ (((own as u32) << 16) | dollar as u32);
        ((h ^ (h >> 16)) as usize) & (MEMO_QUAL_SLOTS - 1)
    }

    #[inline]
    fn get_qual(
        &mut self,
        epoch: (usize, u64),
        own: u16,
        mod_node: u32,
        global: bool,
        dollar: u16,
        segs: &[(u32, u32)],
    ) -> Option<Option<u32>> {
        self.sync_epoch(epoch);
        let sl = self.qual[Self::qual_idx(own, mod_node, dollar, segs[segs.len() - 1].0)];
        (sl.len as usize == segs.len()
            && sl.global == global
            && sl.own == own
            && sl.dollar == dollar
            && sl.mod_node == mod_node
            && segs.iter().enumerate().all(|(i, &(s, _))| sl.segs[i] == s))
        .then(|| (sl.val != NONE).then_some(sl.val))
    }

    #[inline]
    fn put_qual(&mut self, own: u16, mod_node: u32, global: bool, dollar: u16, segs: &[(u32, u32)], val: Option<u32>) {
        let idx = Self::qual_idx(own, mod_node, dollar, segs[segs.len() - 1].0);
        self.qual[idx] = QualSlot {
            len: segs.len() as u8,
            global,
            own,
            dollar,
            mod_node,
            segs: segs_to_arr4(segs),
            val: val.unwrap_or(NONE),
        };
    }
}

/// New nodes worth a pool job for `prescan_uses` (a serial scan takes about 0.5 ns a node).
const PRESCAN_MIN: usize = 1 << 17;
/// Nodes per unit of work of `prescan_uses`.
const PRESCAN_CHUNK: usize = 1 << 13;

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
        self.find_dep_std_first(c, |d| self.exported_in(d, name, depth - 1, seen))
    }

    /// Looks `name` up among the exported macros of crate `c`'s dependencies (excluding `c` itself), `std` first.
    /// Used as the fallback for submodule-qualified paths (`$crate::__priv::mem::offset_of!`) so they cannot loop
    /// back onto crate `c`'s own crate-root `#[macro_export]` macro.
    fn exported_deps(&self, c: u16, name: u32, depth: u32) -> Option<u32> {
        self.find_dep_std_first(c, |d| self.exported(d, name, depth))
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

    fn match_mod_suffix(&self, path_mods: &[u32], d_mods: &[u32]) -> usize {
        path_mods
            .iter()
            .rev()
            .zip(d_mods.iter().rev())
            .take_while(|&(&seg, &mn)| self.arena.payload[mn as usize] == seg)
            .count()
    }

    fn dollar_crate_of(&self, tok: u32) -> Option<u16> {
        let ctx = self.toks.ctx[tok as usize];
        self.hyg.dollar_crate_macro(ctx).map(|m| self.macros[m as usize].crate_id)
    }

    /// Any definition named `name` in crate `c` (for paths through modules). When multiple definitions share `name` in
    /// crate `c` (e.g. `serde_with`'s `de::impls::macros::foreach_map` and `ser::impls::macros::foreach_map`), prefer
    /// the one whose enclosing module path matches the explicit module segments of `path_mods` and, on ties, shares the
    /// deepest common ancestor `MOD` with `at`. With `require_mod == true` and non-empty `path_mods`, a definition
    /// whose enclosing module does not match the trailing segment of `path_mods` is rejected (`None`), so a
    /// submodule-qualified path like `$crate::__priv::mem::offset_of!` cannot false-match a crate-root macro.
    fn any_in_crate_near(&self, c: u16, name: u32, at: u32, path_mods: &[u32], require_mod: bool) -> Option<u32> {
        let list = self.local_defs.get(&(c, name))?;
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
            let seg_match = self.match_mod_suffix(path_mods, &d_mods);
            let common = at_mods.iter().zip(&d_mods).take_while(|(a, b)| a == b).count();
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
        let list = self.local_defs.get(&(c, name))?;
        list.iter().copied().find(|&m| {
            let def = self.macros[m as usize].def_node;
            def != NONE && self.mod_chain(def).is_empty()
        })
    }

    /// Resolves the macro called by the `MACRO_CALL` node `call`.
    pub fn resolve_call(&self, call: u32) -> Option<u32> {
        self.resolve_call_with(call, None)
    }

    /// `resolve_call` reusing a per-worker ancestor context memo during a read-only parallel resolution batch.
    pub(super) fn resolve_call_memo(&self, call: u32, memo: &mut ResolveCtxMemo) -> Option<u32> {
        self.resolve_call_with(call, Some(memo))
    }

    fn resolve_call_with(&self, call: u32, memo: Option<&mut ResolveCtxMemo>) -> Option<u32> {
        let a = &self.arena;
        let global = a.flags(call as usize) & crate::arena::F_GLOBAL != 0;
        let mut segs: SmallBuf<(u32, u32), 8> = SmallBuf::new();
        for c in a.children(call as usize) {
            if a.kind(c) == k::PATH_SEG {
                segs.push((a.payload[c], a.tok_lo[c]));
            }
        }
        self.resolve_path_top(call, segs.as_slice(), global, None, memo)
    }

    /// Resolves a macro path as written at the position of node `at`: `segs` are `(name, first token)` of its
    /// segments (the token gives the hygiene context of `$crate`), `global` is a leading `::`. A call that is not
    /// parsed yet (in the output of an expansion) is resolved at the node that was expanded: its text sits there. A
    /// name no definition has may be a `use` rename of one (`use std::unreachable as never;`, `pub use m::a as b;`):
    /// the renamed path is resolved instead.
    /// Whether `name` is introduced as an alias by any `use ... as name;` item across loaded crates.
    pub(crate) fn is_use_alias(&self, name: u32) -> bool {
        self.with_renames(|r| r.alias_names.contains(&name))
    }

    pub fn resolve_path(&self, at: u32, segs: &[(u32, u32)], global: bool) -> Option<u32> {
        self.resolve_path_top(at, segs, global, None, None)
    }

    /// `resolve_path` reusing a per-worker ancestor context memo during a read-only parallel resolution batch.
    pub(super) fn resolve_path_memo(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        memo: &mut ResolveCtxMemo,
    ) -> Option<u32> {
        self.resolve_path_top(at, segs, global, None, Some(memo))
    }

    /// `resolve_path` for a path whose tokens are not in the expander's buffer (a nested call in a worker's scratch,
    /// `dfs.rs`), reusing a per-worker resolution memo during a read-only parallel batch: `dollar` is the crate a
    /// leading `$crate` names (its token's context says so, which the caller read).
    pub(super) fn resolve_path_with_memo(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        dollar: Option<u16>,
        memo: &mut ResolveCtxMemo,
    ) -> Option<u32> {
        self.resolve_path_top(at, segs, false, dollar, Some(memo))
    }

    fn cached_bare(
        &self,
        at: u32,
        name: u32,
        tag: u8,
        mut memo: Option<&mut ResolveCtxMemo>,
        bare_local: bool,
        compute: impl FnOnce(u16) -> Option<u32>,
    ) -> Option<u32> {
        let (epoch, own, mod_node, inner_block) = match memo.as_deref_mut() {
            Some(m) => self.resolve_context_memo(at, m),
            None => self.resolve_context(at),
        };
        if bare_local && let Some(m) = self.resolve_bare_local(at, own, name) {
            return Some(m);
        }
        let key = (own, mod_node, inner_block, name);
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
        let res = compute(own);
        self.resolve_cache.put(shard, epoch, |s| {
            if tag == 1 { s.bare.insert(key, res) } else { s.imported.insert(key, res) };
        });
        if let Some(m) = memo {
            m.put_bare(tag, key, res);
        }
        res
    }

    /// Top-level resolution with epoch-keyed caching. Bare local `macro_rules!` / block `macro` 2.0 items are always
    /// checked first (before the cache) so textual `doc_before` ordering is 100% exact.
    fn resolve_path_top(
        &self,
        at: u32,
        segs: &[(u32, u32)],
        global: bool,
        dollar: Option<u16>,
        mut memo: Option<&mut ResolveCtxMemo>,
    ) -> Option<u32> {
        let last = segs.last()?.0;
        if segs.len() == 1 && !global {
            return self.cached_bare(at, last, 1, memo, true, |_| {
                self.resolve_path_in(at, segs, false, 0, &mut UseSeen::default(), None, true, true)
            });
        }
        let (epoch, own, mod_node, _) = match memo.as_deref_mut() {
            Some(m) => self.resolve_context_memo(at, m),
            None => self.resolve_context(at),
        };
        let eff_dollar = if segs[0].0 == DOLLAR_CRATE {
            Some(dollar.or_else(|| self.dollar_crate_of(segs[0].1))?)
        } else {
            None
        };
        let (k_own, k_mod) = if eff_dollar.is_some_and(|c| c != own) { (u16::MAX, NONE) } else { (own, mod_node) };
        let memo_qual = segs.len() <= 4 && eff_dollar != Some(u16::MAX);
        let d16 = eff_dollar.unwrap_or(u16::MAX);
        if memo_qual
            && let Some(m) = memo.as_deref_mut()
            && let Some(hit) = m.get_qual(epoch, k_own, k_mod, global, d16, segs)
        {
            return hit;
        }
        let key = QualKey::new(own, mod_node, global, eff_dollar, segs);
        let shard = key.shard();
        if let Some(hit) = self.resolve_cache.get(shard, epoch, |s| s.qual.get(&key).copied()) {
            if memo_qual && let Some(m) = memo {
                m.put_qual(k_own, k_mod, global, d16, segs, hit);
            }
            return hit;
        }
        let res = self.resolve_path_in(at, segs, global, 0, &mut UseSeen::default(), eff_dollar, true, false);
        self.resolve_cache.put(shard, epoch, |s| {
            s.qual.insert(key, res);
        });
        if memo_qual && let Some(m) = memo {
            m.put_qual(k_own, k_mod, global, d16, segs, res);
        }
        res
    }

    /// Ensures `renames` is caught up and computes `(epoch, own_crate, module_node, inner_use_block)` for `at` in a
    /// single ancestor walk.
    fn resolve_context(&self, at: u32) -> ((usize, u64), u16, u32, u32) {
        let a = &self.arena;
        let (rev, inner_block, mod_node, root) = self.with_renames(|r| {
            let has_blocks = !r.block_anchors.is_empty();
            let mut inner_block = if has_blocks && a.kind(at as usize) == k::E_BLOCK && r.block_anchors.contains(&at) {
                at
            } else {
                NONE
            };
            let mut mod_node = NONE;
            let mut cur = at;
            loop {
                let p = a.parent[cur as usize];
                if p == NONE {
                    return (r.rev, inner_block, mod_node, cur);
                }
                match a.kind(p as usize) {
                    k::E_BLOCK if inner_block == NONE && has_blocks && r.block_anchors.contains(&p) => {
                        inner_block = p;
                    }
                    k::MOD if mod_node == NONE => mod_node = p,
                    _ => {}
                }
                cur = p;
            }
        });
        let own = self.root_crate.get(&root).copied().unwrap_or(0);
        ((self.macros.len(), rev), own, mod_node, inner_block)
    }

    /// Cached `resolve_context`: consecutive calls inside the same `E_BLOCK | MOD | FILE` during a read-only parallel
    /// resolution batch reuse the ancestor walk and skip `renames.read()` + `root_crate` lookups.
    fn resolve_context_memo(&self, at: u32, memo: &mut ResolveCtxMemo) -> ((usize, u64), u16, u32, u32) {
        let a = &self.arena;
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

    /// Runs `f` with the visible `use` scope anchors of `at` in priority order: enclosing `E_BLOCK`s that contain
    /// `use`s (innermost first), followed by `module_node(at)`.
    fn with_use_anchors<T>(&self, at: u32, f: impl FnOnce(&Renames, &[u32]) -> T) -> T {
        self.with_renames(|r| {
            let a = &self.arena;
            let has_blocks = !r.block_anchors.is_empty();
            let mut anchors: SmallBuf<u32, 8> = SmallBuf::new();
            if has_blocks && a.kind(at as usize) == k::E_BLOCK && r.block_anchors.contains(&at) {
                anchors.push(at);
            }
            let (mut mod_node, mut cur) = (NONE, at);
            loop {
                let p = a.parent[cur as usize];
                if p == NONE {
                    break;
                }
                match a.kind(p as usize) {
                    k::E_BLOCK if has_blocks && r.block_anchors.contains(&p) => anchors.push(p),
                    k::MOD if mod_node == NONE => mod_node = p,
                    _ => {}
                }
                cur = p;
            }
            anchors.push(mod_node);
            f(r, anchors.as_slice())
        })
    }

    /// A bare macro name through the calling crate's `use`s of it only: an import shadows the preludes and the
    /// dependencies' `macro` items (`use derive_more::From;` then `#[derive(From)]` is derive_more's derive, not core's
    /// unstable builtin `From`, which `resolve_path` finds first).
    /// Only the `use`s visible around `at` count (a module's imports are its own: derive_more's `pub use
    /// derive_more_impl::Debug;` in one module is no `Debug` of another).
    pub(crate) fn resolve_imported(&self, at: u32, name: u32) -> Option<u32> {
        self.resolve_imported_with(at, name, None)
    }

    pub(super) fn resolve_imported_memo(&self, at: u32, name: u32, memo: &mut ResolveCtxMemo) -> Option<u32> {
        self.resolve_imported_with(at, name, Some(memo))
    }

    fn resolve_imported_with(&self, at: u32, name: u32, memo: Option<&mut ResolveCtxMemo>) -> Option<u32> {
        self.cached_bare(at, name, 2, memo, false, |own| {
            self.resolve_local_use(at, own, name, 0, &mut UseSeen::default(), true)
        })
    }

    /// Resolves bare `name` through explicit `use` imports visible at `at` (enclosing block innermost-first, else the
    /// same module). With `dep_fallback == false`, an import whose target crate neither defines nor `use`-reexports
    /// `name` (e.g. `use dep::panic;` for a non-macro module/fn) returns `None` instead of leaking a dependency's
    /// macro from `dep`.
    fn resolve_local_use(
        &self,
        at: u32,
        own: u16,
        name: u32,
        depth: u32,
        seen: &mut UseSeen,
        dep_fallback: bool,
    ) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        let cands: Vec<u32> = self.with_use_anchors(at, |r, anchors| {
            let mut out = Vec::new();
            for &anc in anchors {
                for map in [&r.scoped_ren, &r.scoped_plain] {
                    if let Some(vs) = map.get(&(own, anc, name)) {
                        out.extend(vs.iter().copied().filter(|&t| !seen.visited(t, depth, dep_fallback)));
                    }
                }
            }
            out
        });
        for t in cands {
            let (path, glob) = self.use_path(t);
            if path.is_empty() || (path.len() == 1 && !glob && path[0].0 == name) {
                continue;
            }
            if !seen.enter(t, &[], depth, dep_fallback) {
                continue;
            }
            let found = self.resolve_path_in(t, &path, glob, depth + 1, seen, None, dep_fallback, false);
            seen.leave();
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// Resolves bare `seg` through glob `use ...::*;` imports visible at `at` (enclosing block innermost-first, else
    /// the same module), with `dep_fallback = false` so a glob only matches macros actually exported by its target.
    fn resolve_local_glob(&self, at: u32, own: u16, seg: (u32, u32), depth: u32, seen: &mut UseSeen) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        let cands: Vec<u32> = self.with_use_anchors(at, |r, anchors| {
            if !r.globs.contains_key(&own) {
                return Vec::new();
            }
            let mut out = Vec::new();
            for &anc in anchors {
                if let Some(gs) = r.scoped_globs.get(&(own, anc)) {
                    out.extend(gs.iter().copied().filter(|&t| !seen.visited(t, depth, false)));
                }
            }
            out
        });
        for t in cands {
            let (mut path, glob) = self.use_path(t);
            if path.is_empty() {
                continue;
            }
            if !seen.enter(t, &[], depth, false) {
                continue;
            }
            path.push(seg);
            let found = self.resolve_path_in(t, &path, glob, depth + 1, seen, None, false, false);
            seen.leave();
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// Resolves bare `seg` through `#[macro_use] extern crate <dep>;` declarations visible at `at` (checked in reverse
    /// declaration order so later `#[macro_use]` items shadow earlier ones, and ahead of implicit `std`/`core` prelude
    /// fallback). Only `<dep>`'s crate-root exports and crate-root `pub use` re-exports are matched (`dep_fallback =
    /// false`), so `<dep>`'s own dependencies cannot leak.
    fn resolve_macro_use_extern(
        &self,
        at: u32,
        own: u16,
        seg: (u32, u32),
        depth: u32,
        seen: &mut UseSeen,
    ) -> Option<u32> {
        if depth >= 8 {
            return None;
        }
        let last = seg.0;
        let targets: SmallBuf<u32, 4> = self.with_renames(|r| {
            let mut out = SmallBuf::new();
            let Some(list) = r.macro_use_externs.get(&own) else {
                return out;
            };
            for e in list.iter().rev() {
                if e.anchor != NONE && !self.is_descendant(at, e.anchor) {
                    continue;
                }
                if let Some(filter) = &e.filter
                    && !filter.contains(&last)
                {
                    continue;
                }
                out.push(e.target);
            }
            out
        });
        if targets.as_slice().is_empty() {
            return None;
        }
        for &target in targets.as_slice() {
            if target == concorde_lex::sym::KW_SELF_LOWER {
                continue;
            }
            let target_cow = String::from_utf8_lossy(self.syms.text(&self.src, target));
            let dep = self.crates[own as usize]
                .deps
                .iter()
                .find(|(n, _)| n == target_cow.as_ref())
                .map(|&(_, c)| c)
                .or_else(|| self.crate_by_name.get(target_cow.as_ref()).copied());
            let Some(dep) = dep else {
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
            let (renamed, plain, globs) = self.renamed_for(dep, last, false, NONE);
            let mut explicit: Vec<(u32, usize, u8)> = Vec::new();
            for t in renamed.into_iter().chain(plain) {
                if self.module_node(t) == NONE && self.use_vis_rank(t) == 2 {
                    explicit.push((t, 1, 2));
                }
            }
            if let Some(m) = self.try_use_cands(&explicit, &[], None, false, depth, seen, false) {
                return Some(m);
            }
            let root_globs: Vec<(u32, usize, u8)> = globs
                .into_iter()
                .filter(|&t| self.module_node(t) == NONE && self.use_vis_rank(t) == 2)
                .map(|t| (t, 1, 2))
                .collect();
            if let Some(m) = self.try_use_cands(&root_globs, &[], Some(seg), false, depth, seen, false) {
                return Some(m);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_use_cands(
        &self,
        cands: &[(u32, usize, u8)],
        tail: &[(u32, u32)],
        extra_last: Option<(u32, u32)>,
        skip_empty: bool,
        depth: u32,
        seen: &mut UseSeen,
        dep_fallback: bool,
    ) -> Option<u32> {
        for &(t, _, _) in cands {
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
            let found = self.resolve_path_in(t, &path, glob, depth + 1, seen, None, dep_fallback, false);
            seen.leave();
            if found.is_some() {
                return found;
            }
        }
        None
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
    ) -> Option<u32> {
        let last = segs.last()?.0;
        let bare = segs.len() == 1 && !global;
        let own = self.crate_of(at);
        if bare {
            // 1. Textual `macro_rules!` and enclosing-block `macro` (2.0) items.
            if !skip_bare_local
                && let Some(m) = self.resolve_bare_local(at, own, last)
            {
                return Some(m);
            }
            // 2. Explicit `use` imports visible at `at` shadow `#[macro_export]` preludes and dependencies
            // (`use futures_util::select_biased;` beats `crossbeam_channel::select_biased`).
            if let Some(m) = self.resolve_local_use(at, own, last, depth, seen, false) {
                return Some(m);
            }
            // 3. When multiple macros share `last` (e.g. `bevy_encase_derive::ShaderType` vs
            // `encase_derive::ShaderType`), visible glob imports (`use bevy_render::render_resource::*;`) also
            // shadow transitive `exported` dependency guesses.
            if self.by_name.get(&last).is_some_and(|v| v.len() > 1)
                && let Some(m) = self.resolve_local_glob(at, own, segs[0], depth, seen)
            {
                return Some(m);
            }
            // 3.5. `#[macro_use] extern crate dep;` shadows implicit `std`/`core` prelude macros (e.g.
            // `#[macro_use] extern crate macro_rules_attribute;` shadowing builtin `#[derive(..)]`).
            if let Some(m) = self.resolve_macro_use_extern(at, own, segs[0], depth, seen) {
                return Some(m);
            }
            // 4. Exported macros of this crate and its dependencies, else any local definition in this crate.
            if self.by_name.contains_key(&last)
                && let Some(m) = self.exported(own, last, 4).or_else(|| self.any_in_crate_near(own, last, at, &[], false))
            {
                return Some(m);
            }
        } else if let Some(m) = self.resolve_direct(at, own, segs, dollar) {
            return Some(m);
        }
        if depth >= 8 {
            return None;
        }
        // The renames of the crate the path names (`icu_locale_core::subtags::script!` is that crate's
        // `pub use subtags_script as script;`), else of the calling crate.
        let rc = if segs.len() > 1 { self.path_crate(at, segs, dollar) } else { None };
        let target_crate = rc.unwrap_or(own);
        let path_mod_segs = if bare { vec![] } else { self.path_mod_segs(at, own, segs, rc) };
        let path_mods: Vec<u32> = path_mod_segs.iter().map(|&(s, _)| s).collect();
        let has_mods = !path_mods.is_empty();
        let trail_mod = path_mods.last().copied().unwrap_or(NONE);
        let (renamed, plain, globs) = self.renamed_for(target_crate, last, bare, trail_mod);
        let at_mod = self.module_node(at);
        let cross_crate = rc.is_some_and(|c| c != own);
        let visible_reexport = |t: u32, vis: u8| -> bool {
            if dep_fallback || bare || vis > 0 {
                return true;
            }
            if cross_crate {
                return false;
            }
            let t_mod = self.module_node(t);
            t_mod == NONE || (at_mod != NONE && self.is_descendant(at_mod, t_mod))
        };
        // Follow explicit `use` imports in the matching module first (preferring deeper module-path match and `pub use`
        // over private `use`), then globs in that module, then explicit `use`s in other modules of the target crate.
        // This ensures `pub mod encase { pub use bevy_encase_derive::ShaderType; pub use encase::*; }` (re-exported
        // via `pub use self::encase::ShaderType;`) shadows both `encase::*` and private `use encase::ShaderType;` in
        // sibling modules (`buffer_vec`).
        let mut explicit_match: Vec<(u32, usize, u8)> = vec![];
        let mut explicit_other: Vec<(u32, usize, u8)> = vec![];
        for (is_rename, t) in renamed.into_iter().map(|t| (true, t)).chain(plain.into_iter().map(|t| (false, t))) {
            let mm = if bare { 1 } else { self.use_mod_match(t, &path_mods) };
            let vis = self.use_vis_rank(t);
            if !visible_reexport(t, vis) {
                continue;
            }
            if bare || mm > 0 {
                explicit_match.push((t, mm, vis));
            } else if rc.is_some() || is_rename {
                explicit_other.push((t, mm, vis));
            }
        }
        if !bare {
            if explicit_match.len() > 1 {
                explicit_match.sort_by(|a, b| (b.1, b.2).cmp(&(a.1, a.2)));
            }
            if explicit_other.len() > 1 {
                explicit_other.sort_by(|a, b| b.2.cmp(&a.2));
            }
        }
        if let Some(m) = self.try_use_cands(&explicit_match, &[], None, false, depth, seen, dep_fallback) {
            return Some(m);
        }
        // When `path_mods` is empty (`futures::join!`, `$crate::select_biased_internal!`), check other-module `pub use`
        // re-exports in the target crate before crate-root globs. When `path_mods` names a module
        // (`bevy_render::render_resource::ShaderType`), check that module's globs before unrelated modules.
        if !has_mods
            && let Some(m) = self.try_use_cands(&explicit_other, &[], None, false, depth, seen, dep_fallback)
        {
            return Some(m);
        }
        let rank_uses = |cands: Vec<u32>, mods: &[u32], allow_bare: bool| -> Vec<(u32, usize, u8)> {
            let mut out: Vec<(u32, usize, u8)> = cands
                .into_iter()
                .filter_map(|t| {
                    let mm = if allow_bare && bare { 1 } else { self.use_mod_match(t, mods) };
                    let vis = self.use_vis_rank(t);
                    (mm > 0 && visible_reexport(t, vis)).then_some((t, mm, vis))
                })
                .collect();
            if !(allow_bare && bare) && out.len() > 1 {
                out.sort_by(|a, b| (b.1, b.2).cmp(&(a.1, a.2)));
            }
            out
        };
        // Then the glob imports (`use proc_macro::*;` for bare calls, or `pub mod cfg { pub(crate) use
        // bevy_platform::cfg::*; }` for module-qualified calls like `cfg::arc!` / `crate::cfg::arc!`), as `path::name`.
        if bare || segs.len() >= 2 {
            let last_seg = *segs.last()?;
            let matched_globs = rank_uses(globs, &path_mods, true);
            if let Some(m) = self.try_use_cands(&matched_globs, &[], Some(last_seg), false, depth, seen, dep_fallback) {
                return Some(m);
            }
        }
        // Module-prefix re-exports (`pub mod __priv { pub use core::mem; }` -> `$crate::__priv::mem::offset_of!`,
        // `std::mem::offset_of!` -> `pub use core::mem;`, or a crate-root/module glob re-exporting a submodule like
        // `bevy`'s `pub use bevy_internal::*;` -> `bevy::prelude::info!`): rewrite a module segment through its visible
        // `use` in its enclosing module and append the remaining tail segments.
        if has_mods {
            let last_seg = *segs.last()?;
            for idx in (0..path_mod_segs.len()).rev() {
                let (m_ren, m_plain) = self.renamed_explicit(target_crate, path_mod_segs[idx].0);
                if !m_ren.is_empty() || !m_plain.is_empty() {
                    let cands = rank_uses(m_ren.into_iter().chain(m_plain).collect(), &path_mods[..idx], false);
                    if let Some(m) = self.try_use_cands(
                        &cands,
                        &path_mod_segs[idx + 1..],
                        Some(last_seg),
                        true,
                        depth,
                        seen,
                        dep_fallback,
                    ) {
                        return Some(m);
                    }
                }
                let parent_mod = if idx == 0 { NONE } else { path_mods[idx - 1] };
                // A declared `mod <seg>` in `parent_mod` shadows any glob import of the same module name, so
                // skip crate-root/module globs when `seg` is already a local submodule (prevents `O(G^depth)`
                // fanout across crate-root `pub use sub::*;` re-exports in Bevy subcrates).
                if !self.has_submod(target_crate, parent_mod, path_mod_segs[idx].0) {
                    let pglobs = self.globs_in_mod(target_crate, parent_mod);
                    if !pglobs.is_empty() {
                        let cands = rank_uses(pglobs, &path_mods[..idx], false);
                        if let Some(m) = self.try_use_cands(
                            &cands,
                            &path_mod_segs[idx..],
                            Some(last_seg),
                            true,
                            depth,
                            seen,
                            dep_fallback,
                        ) {
                            return Some(m);
                        }
                    }
                }
            }
        }
        if has_mods
            && dep_fallback
            && let Some(m) = self.try_use_cands(&explicit_other, &[], None, false, depth, seen, dep_fallback)
        {
            return Some(m);
        }
        // Last, a path into a crate finds the exported macros of its dependencies (std first). For a
        // submodule-qualified path (`$crate::__priv::mem::offset_of!`), skip the target crate's own root
        // `#[macro_export]` so a wrapper macro cannot loop back onto itself.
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
    fn path_mod_segs(&self, at: u32, own: u16, segs: &[(u32, u32)], rc: Option<u16>) -> Vec<(u32, u32)> {
        let prefix = &segs[..segs.len().saturating_sub(1)];
        if let Some(&(first, _)) = prefix.first()
            && matches!(self.syms.text(&self.src, first), b"self" | b"super")
        {
            let mut out: Vec<(u32, u32)> =
                self.mod_chain(at).into_iter().map(|m| (self.arena.payload[m as usize], 0)).collect();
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
            let s = String::from_utf8_lossy(self.syms.text(&self.src, first));
            s.as_ref() == self.crates[c as usize].name
                || self.crates[own as usize].deps.iter().any(|(n, d)| *d == c && n == s.as_ref())
                || self.extern_alias(own, first).is_some()
        });
        prefix[usize::from(skip_first)..]
            .iter()
            .copied()
            .filter(|&(s, _)| s != DOLLAR_CRATE && !self.is_path_kw(s))
            .collect()
    }

    /// Matches all segments of `path_mods` against the trailing enclosing modules of `t` (or returns `1` for
    /// crate-root `t` when `path_mods` is empty). Requiring every segment of `path_mods` to match prevents a
    /// shallower module with the same trailing name (`bevy_internal::prelude`) from false-matching a deeper path
    /// (`crate::app::prelude::*`).
    fn use_mod_match(&self, t: u32, path_mods: &[u32]) -> usize {
        let m = self.module_node(t);
        if path_mods.is_empty() {
            return usize::from(m == NONE);
        }
        if m == NONE {
            return 0;
        }
        let matched = self.match_mod_suffix(path_mods, &self.mod_chain(t));
        if matched == path_mods.len() { matched } else { 0 }
    }

    /// Records newly linked, cfg-evaluated submodule ranges so `with_renames` indexes their `use` / `extern crate`
    /// items if the scan had already moved past them before their `mod name;` declaration linked them.
    pub(super) fn note_linked_uses(&mut self, ranges: &[(usize, usize)]) {
        let r = self.renames.get_mut().unwrap_or_else(|e| e.into_inner());
        if r.upto == 0 {
            return;
        }
        for &(lo, hi) in ranges {
            if lo < r.upto {
                r.relink.push((lo, hi.min(r.upto)));
            }
        }
    }

    /// Runs `f` with a shared read guard on an up-to-date `Renames` (write-locking only when the arena grew or a
    /// preloaded submodule file below `upto` was newly linked).
    fn with_renames<T>(&self, f: impl FnOnce(&Renames) -> T) -> T {
        let n = self.arena.len().min(self.dead.len());
        {
            let r = self.renames.read().unwrap_or_else(|e| e.into_inner());
            if r.upto >= n && r.relink.is_empty() {
                return f(&r);
            }
        }
        self.scan_uses_write();
        let r = self.renames.read().unwrap_or_else(|e| e.into_inner());
        f(&r)
    }

    /// Scans any newly added (or newly linked) `EXTERN_CRATE` and `USE_TREE` nodes into `self.renames`.
    fn scan_uses_write(&self) {
        let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
        let a = &self.arena;
        let n = a.len().min(self.dead.len());
        let mut memo = Default::default();
        if !r.relink.is_empty() {
            let relink = std::mem::take(&mut r.relink);
            let limit = r.upto.min(n);
            for (lo, hi) in relink {
                for i in lo..hi.min(limit) {
                    if matches!(a.kind(i), k::EXTERN_CRATE | k::MOD | USE_TREE) {
                        self.take_use(&mut r, i, &mut memo);
                    }
                }
            }
        }
        if r.upto < n {
            for i in std::mem::take(&mut r.cands) {
                self.take_use(&mut r, i as usize, &mut memo);
            }
            let from = r.upto.max(r.ahead);
            for i in from..n {
                if matches!(a.kind(i), k::EXTERN_CRATE | k::MOD | USE_TREE) {
                    self.take_use(&mut r, i, &mut memo);
                }
            }
        }
        r.upto = r.upto.max(n);
        r.ahead = r.ahead.max(r.upto);
    }

    /// The `USE_TREE` leaves of crate `c` that rename something to `name`, those that import `name` as it is, and the
    /// relevant glob leaves (all globs for a bare fallback, or only globs in a module named `trail_mod` for a qualified
    /// path), the arena scanned as far as it grew.
    fn renamed_for(&self, c: u16, name: u32, bare: bool, trail_mod: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        self.with_renames(|r| {
            let globs = if bare {
                r.globs.get(&c).cloned().unwrap_or_default()
            } else {
                r.globs_by_mod.get(&(c, trail_mod)).cloned().unwrap_or_default()
            };
            (
                r.map.get(&(c, name)).cloned().unwrap_or_default(),
                r.plain.get(&(c, name)).cloned().unwrap_or_default(),
                globs,
            )
        })
    }

    /// Explicit renaming and plain `USE_TREE` leaves of crate `c` for `name` (without cloning `globs`).
    fn renamed_explicit(&self, c: u16, name: u32) -> (Vec<u32>, Vec<u32>) {
        self.with_renames(|r| {
            (
                r.map.get(&(c, name)).cloned().unwrap_or_default(),
                r.plain.get(&(c, name)).cloned().unwrap_or_default(),
            )
        })
    }

    /// Glob `USE_TREE` leaves in module `mod_sym` (`NONE` for crate root) of crate `c`.
    fn globs_in_mod(&self, c: u16, mod_sym: u32) -> Vec<u32> {
        self.with_renames(|r| r.globs_by_mod.get(&(c, mod_sym)).cloned().unwrap_or_default())
    }

    /// Whether crate `c` declares a live `mod <name>` inside module `parent_mod` (`NONE` for crate root).
    fn has_submod(&self, c: u16, parent_mod: u32, name: u32) -> bool {
        self.with_renames(|r| r.submods.contains(&(c, parent_mod, name)))
    }

    /// The crate name an `extern crate name as alias;` of crate `c` gives `alias`.
    fn extern_alias(&self, c: u16, alias: u32) -> Option<u32> {
        self.with_renames(|r| r.externs.get(&(c, alias)).copied())
    }

    /// Single upward walk from `n` returning `(crate, innermost enclosing E_BLOCK|MOD, innermost enclosing MOD)`,
    /// memoized at `FILE` nodes so repeated `use` items in the same file stop at their `FILE` root.
    fn use_walk_raw(
        &self,
        n: u32,
        memo: &mut concorde_cpu::FxMap<u32, (Option<u16>, u32, u32)>,
        cache_file: bool,
    ) -> (Option<u16>, u32, u32) {
        let a = &self.arena;
        let (mut anchor, mut mod_node) = (NONE, NONE);
        let mut x = n;
        loop {
            let p = a.parent[x as usize];
            if p == NONE {
                return (self.root_crate.get(&x).copied(), anchor, mod_node);
            }
            match a.kind(p as usize) {
                k::MOD => {
                    if anchor == NONE {
                        anchor = p;
                    }
                    if mod_node == NONE {
                        mod_node = p;
                    }
                }
                k::E_BLOCK if anchor == NONE => anchor = p,
                k::FILE => {
                    let cached = memo.get(&p).copied().or_else(|| {
                        if !cache_file {
                            return None;
                        }
                        let v = self.use_walk_raw(p, memo, false);
                        memo.insert(p, v);
                        Some(v)
                    });
                    if let Some((cr, fa, fm)) = cached {
                        return (
                            cr,
                            if anchor == NONE { fa } else { anchor },
                            if mod_node == NONE { fm } else { mod_node },
                        );
                    }
                }
                _ => {}
            }
            x = p;
        }
    }

    fn use_walk(
        &self,
        n: u32,
        memo: &mut concorde_cpu::FxMap<u32, (Option<u16>, u32, u32)>,
    ) -> Option<(u16, u32, u32)> {
        let (cr, anchor, mod_node) = self.use_walk_raw(n, memo, true);
        cr.map(|c| (c, anchor, mod_node))
    }

    /// Extracts active `#[macro_use]` / `#[macro_use(a, b)]` (including through `#[cfg_attr]`) on `EXTERN_CRATE` node
    /// `i`. Returns `None` if no active `macro_use` attribute is present, `Some(None)` for unfiltered `#[macro_use]`,
    /// or `Some(Some(names))` when every active `macro_use` attribute specifies an explicit filter list.
    fn extern_macro_use(&self, i: usize) -> Option<Option<Vec<u32>>> {
        let a = &self.arena;
        let t = &self.toks;
        let mut found = false;
        let mut all = false;
        let mut names: Vec<u32> = Vec::new();
        for c in a.children(i) {
            if a.kind(c) != k::ATTR || a.flags(c) & 1 != 0 || self.dead[c] != 0 {
                continue;
            }
            for (lo, hi) in self.attr_effective(c) {
                if lo < hi && t.kind[lo] == kind::IDENT && t.aux[lo] == self.names.macro_use {
                    found = true;
                    if lo + 1 >= hi {
                        all = true;
                    } else if kind::is_open(t.kind[lo + 1]) {
                        let inner_hi = hi.saturating_sub(1);
                        for k in (lo + 2)..inner_hi {
                            if t.kind[k] == kind::IDENT {
                                let s = t.aux[k];
                                if !names.contains(&s) {
                                    names.push(s);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !found {
            None
        } else if all {
            Some(None)
        } else {
            Some(Some(names))
        }
    }

    /// Read-only extraction of one `EXTERN_CRATE` or `USE_TREE` node (safe to run in parallel across chunks).
    fn extract_use(
        &self,
        i: usize,
        memo: &mut concorde_cpu::FxMap<u32, (Option<u16>, u32, u32)>,
    ) -> Option<UseEntry> {
        let a = &self.arena;
        let kd = a.kind(i);
        if kd == k::EXTERN_CRATE {
            if self.is_dead(i) {
                return None;
            }
            let alias = a.children(i).find(|&c| a.kind(c) == NAME).map_or(NONE, |c| a.payload[c]);
            let macro_use_node = if self.extern_macro_use(i).is_some() { i as u32 } else { NONE };
            if alias == NONE && macro_use_node == NONE {
                return None;
            }
            let (cr, anchor, _) = self.use_walk(i as u32, memo)?;
            return Some(UseEntry::Extern { cr, anchor, alias, target: a.payload[i], macro_use_node });
        }
        if kd == k::MOD {
            if self.is_dead(i) || a.payload[i] == NONE {
                return None;
            }
            let (cr, anchor, parent_mn) = self.use_walk(i as u32, memo)?;
            if anchor != parent_mn {
                return None;
            }
            let parent_mod_sym = if parent_mn == NONE { NONE } else { a.payload[parent_mn as usize] };
            return Some(UseEntry::Mod { cr, parent_mod_sym, name: a.payload[i] });
        }
        if kd != USE_TREE || self.is_dead(i) || a.payload[i] == concorde_lex::sym::UNDERSCORE {
            return None;
        }
        let flags = a.flags(i);
        if flags & F_GROUP != 0 {
            return None;
        }
        if flags & F_GLOB != 0 {
            let (cr, anchor, mn) = self.use_walk(i as u32, memo)?;
            let mod_sym = if mn == NONE { NONE } else { a.payload[mn as usize] };
            return Some(UseEntry::Glob { cr, anchor, mod_sym, node: i as u32 });
        }
        if a.payload[i] != NONE {
            let (cr, anchor, _) = self.use_walk(i as u32, memo)?;
            return Some(UseEntry::Renamed { cr, anchor, name: a.payload[i], node: i as u32 });
        }
        let seg = a.children(i).filter(|&s| a.kind(s) == k::PATH_SEG).last()?;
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
        if name == concorde_lex::sym::KW_SELF_LOWER {
            return None;
        }
        let (cr, anchor, _) = self.use_walk(i as u32, memo)?;
        Some(UseEntry::Plain { cr, anchor, name, node: i as u32 })
    }

    /// Commits one extracted `UseEntry` into `Renames`.
    fn insert_use(&self, r: &mut Renames, e: UseEntry) {
        let record_anchor = |r: &mut Renames, anchor: u32| {
            if anchor != NONE && self.arena.kind(anchor as usize) == k::E_BLOCK {
                r.block_anchors.insert(anchor);
            }
            r.rev += 1;
        };
        match e {
            UseEntry::Extern { cr, anchor, alias, target, macro_use_node } => {
                if alias != NONE {
                    r.externs.insert((cr, alias), target);
                }
                if macro_use_node != NONE
                    && let Some(filter) = self.extern_macro_use(macro_use_node as usize)
                {
                    let entry = r.macro_use_externs.entry(cr).or_default();
                    if !entry.iter().any(|x| x.node == macro_use_node) {
                        entry.push(MacroUseExtern { node: macro_use_node, anchor, target, filter });
                    }
                }
                r.rev += 1;
            }
            UseEntry::Mod { cr, parent_mod_sym, name } => {
                if r.submods.insert((cr, parent_mod_sym, name)) {
                    r.rev += 1;
                }
            }
            UseEntry::Glob { cr, anchor, mod_sym, node } => {
                record_anchor(r, anchor);
                r.globs.entry(cr).or_default().push(node);
                r.scoped_globs.entry((cr, anchor)).or_default().push(node);
                r.globs_by_mod.entry((cr, mod_sym)).or_default().push(node);
            }
            UseEntry::Renamed { cr, anchor, name, node } => {
                record_anchor(r, anchor);
                r.map.entry((cr, name)).or_default().push(node);
                r.scoped_ren.entry((cr, anchor, name)).or_default().push(node);
                r.alias_names.insert(name);
            }
            UseEntry::Plain { cr, anchor, name, node } => {
                record_anchor(r, anchor);
                r.plain.entry((cr, name)).or_default().push(node);
                r.scoped_plain.entry((cr, anchor, name)).or_default().push(node);
            }
        }
    }

    /// What the scan of the renaming `use` leaves makes of node `i` (an `EXTERN_CRATE` or a `USE_TREE`).
    fn take_use(
        &self,
        r: &mut Renames,
        i: usize,
        memo: &mut concorde_cpu::FxMap<u32, (Option<u16>, u32, u32)>,
    ) {
        if let Some(e) = self.extract_use(i, memo) {
            self.insert_use(r, e);
        }
    }

    /// Feeds `EXTERN_CRATE` and `USE_TREE` candidates already collected during `kill_scan` over contiguous range
    /// `lo..hi` straight into `renames`, advancing `r.ahead` so `prescan_uses` / `scan_uses_write` never rescan it.
    pub(super) fn record_scanned_uses(&self, lo: usize, hi: usize, uses: Vec<u32>) {
        if hi <= lo {
            return;
        }
        let n = self.arena.len().min(self.dead.len());
        if hi > n {
            return;
        }
        let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
        let start = r.upto.max(r.ahead);
        if lo == start {
            r.cands.extend(uses);
            r.ahead = hi;
        }
    }

    /// Finds and extracts, on the pool, the `EXTERN_CRATE` and `USE_TREE` nodes among the arena nodes the scan has not
    /// reached yet (as well as any large batch queued by `kill_scan`), then commits them into `renames` on this thread
    /// so subsequent parallel resolution workers never serialize on `renames.write()`. Not from inside a pool job.
    pub(crate) fn prescan_uses(&self) {
        let n = self.arena.len().min(self.dead.len());
        let (pending_cands, start) = {
            let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
            let cands = if r.cands.len() >= 1024 { std::mem::take(&mut r.cands) } else { Vec::new() };
            let start = r.upto.max(r.ahead);
            (cands, start)
        };
        if !pending_cands.is_empty() {
            const CAND_CHUNK: usize = 512;
            let extracted = self.par_map_blocks(pending_cands.len().div_ceil(CAND_CHUNK), 1, 256, |ch| {
                let lo = ch * CAND_CHUNK;
                let hi = (lo + CAND_CHUNK).min(pending_cands.len());
                let mut memo = Default::default();
                pending_cands[lo..hi].iter().filter_map(|&i| self.extract_use(i as usize, &mut memo)).collect::<Vec<_>>()
            });
            let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
            for e in extracted.into_iter().flatten() {
                self.insert_use(&mut r, e);
            }
            r.upto = r.upto.max(start);
        }
        if n >= start + PRESCAN_MIN {
            let a = &self.arena;
            let found = self.par_map_blocks((n - start).div_ceil(PRESCAN_CHUNK), 1, 256, |ch| {
                let lo = start + ch * PRESCAN_CHUNK;
                let hi = (lo + PRESCAN_CHUNK).min(n);
                let mut memo = Default::default();
                a.head[lo..hi]
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| matches!((**h & 0xFFFF) as u16, k::EXTERN_CRATE | k::MOD | USE_TREE))
                    .filter_map(|(off, _)| self.extract_use(lo + off, &mut memo))
                    .collect::<Vec<_>>()
            });
            let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
            let mut memo = Default::default();
            for i in std::mem::take(&mut r.cands) {
                self.take_use(&mut r, i as usize, &mut memo);
            }
            for e in found.into_iter().flatten() {
                self.insert_use(&mut r, e);
            }
            r.upto = r.upto.max(n);
            r.ahead = r.ahead.max(n);
        }
        self.with_renames(|_| ());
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
            return dollar.or_else(|| self.dollar_crate_of(segs[0].1));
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
        let direct = if self.is_path_kw(first) {
            Some(own)
        } else {
            let first_cow = String::from_utf8_lossy(self.syms.text(&self.src, first));
            // An `extern crate` alias (`_serde::__require_serde_not_serde_core!()` after `extern crate serde as
            // _serde;`: serde's no-op, not serde_core's `compile_error!` that ron's dependency on serde_core gave).
            by_name(first_cow.as_ref()).or_else(|| {
                self.extern_alias(own, first)
                    .and_then(|a| by_name(String::from_utf8_lossy(self.syms.text(&self.src, a)).as_ref()))
            })
        };
        if direct.is_some() || depth >= 4 {
            return direct;
        }
        // Follow `use` imports of the leading module segment in the calling module (or an enclosing module of the same
        // crate) into an external crate (`use powerfmt::smart_display::{self, ..};` -> `smart_display::padded_width_of!`).
        let (renamed, plain) = self.renamed_explicit(own, first);
        let module = self.module_node(at);
        let try_ext = |t: u32, path: &[(u32, u32)]| self.path_crate_in(t, path, None, depth + 1).filter(|&c| c != own);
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
                if let Some(c) = try_ext(t, &path) {
                    return Some(c);
                }
            } else {
                outer.push((t, path));
            }
        }
        outer.into_iter().find_map(|(t, path)| try_ext(t, &path))
    }

    /// Bare-name local scopes in `at`'s crate: textual `macro_rules!` scope, then enclosing-block `macro` (2.0) items.
    fn resolve_bare_local(&self, call: u32, own: u16, last: u32) -> Option<u32> {
        let list = self.local_defs.get(&(own, last))?;
        // Textual scope: the nearest preceding visible definition.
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
        // A `macro` (2.0) item of a block around the call: block items are in scope in the whole block, and the
        // innermost block wins (two fns of `std::ffi::os_str` each define their own `macro spec_str`).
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

    fn resolve_direct(&self, at: u32, own: u16, segs: &[(u32, u32)], dollar: Option<u16>) -> Option<u32> {
        let call = at;
        let last = segs.last()?.0;
        let rc = self.path_crate(call, segs, dollar);
        if segs[0].0 == DOLLAR_CRATE && rc.is_none() {
            return None;
        }
        let mods: Vec<u32> = self.path_mod_segs(call, own, segs, rc).into_iter().map(|(s, _)| s).collect();
        match rc {
            // Crate-root path (`krate::m!`, `$crate::m!`, `crate::m!`, or `super::m!` from a depth-1 module):
            // `#[macro_export]` macros and crate-root local definitions only (never a private `macro_rules!` buried in
            // an unrelated submodule).
            Some(c) if mods.is_empty() => {
                self.exports.get(&(c, last)).copied().or_else(|| self.at_crate_root(c, last))
            }
            Some(c) => self.any_in_crate_near(c, last, call, &mods, true),
            // Relative module path (`m::helper!`, `io::const_error!`): match a local definition in that module first;
            // re-exports, globs, and dependency exports follow in `resolve_path_in`.
            None => self.any_in_crate_near(own, last, call, &mods, !mods.is_empty()),
        }
    }
}
