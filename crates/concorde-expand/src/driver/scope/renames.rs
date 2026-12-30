//! Incremental `use`, `mod`, and `extern crate` index (`Renames`) scanned on demand or in parallel (`prescan_uses`).

use super::{F_GLOB, F_GROUP, NAME, USE_TREE};
use crate::arena::{NONE, k};
use crate::driver::Expander;
use crate::tok::kind;

/// New nodes worth a pool job for `prescan_uses` (a serial scan takes about 0.5 ns a node).
const PRESCAN_MIN: usize = 1 << 17;
/// Nodes per unit of work of `prescan_uses`.
const PRESCAN_CHUNK: usize = 1 << 13;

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
pub(super) struct MacroUseExtern {
    pub(super) node: u32,
    pub(super) anchor: u32,
    pub(super) target: u32,
    /// `None` for unfiltered `#[macro_use]`; `Some(names)` for `#[macro_use(name1, name2)]`.
    pub(super) filter: Option<Vec<u32>>,
}

/// What a snapshot keeps of `Renames`: enough to make it again, and what every program asks for.
#[derive(Clone, Default)]
pub struct SavedUses {
    /// The nodes that have entries, crate by crate; among the uses of one name their order is kept.
    pub nodes: Vec<u32>,
    /// Where each crate's nodes end.
    pub ends: Vec<u32>,
    /// `alias_names` and `block_anchors`, sorted.
    pub aliases: Vec<u32>,
    pub anchors: Vec<u32>,
}

impl SavedUses {
    fn nodes_of(&self, krate: usize) -> &[u32] {
        let Some(&end) = self.ends.get(krate) else { return &[] };
        let start = if krate == 0 { 0 } else { self.ends[krate - 1] };
        self.nodes.get(start as usize..end as usize).unwrap_or(&[])
    }
}

/// The index of a snapshot's nodes, the first `len`, with a table per crate that is filled at its first use.
struct Before {
    len: usize,
    saved: SavedUses,
    tables: Vec<std::sync::OnceLock<Box<Renames>>>,
}

/// The `use`, `mod`, and `extern crate` index of the arena's first `upto` nodes. In a program on a snapshot the entries
/// of the snapshot's nodes are in `before`: `Expander::uses_of` gives both.
#[derive(Default)]
pub struct Renames {
    before: Option<Box<Before>>,
    upto: usize,
    /// Monotonic revision incremented whenever a new `use`, `mod`, or `extern crate` entry is inserted.
    pub(crate) rev: u64,
    /// Monotonic revision incremented ONLY for non-block (`MOD`/crate-root) `use`, `mod`, or `extern crate` entries,
    /// so body-local `use` items inside `E_BLOCK` never trigger a full-arena `attr_scan`.
    pub(crate) mod_rev: u64,
    /// `E_BLOCK` anchors that received new block-local `use` or `extern crate` entries since the last `attr_scan`.
    block_use_anchors: Vec<u32>,
    pub(super) map: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    pub(super) plain: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    pub(super) globs: concorde_cpu::FxMap<u16, Vec<u32>>,
    /// Scope-anchored indexes keyed by `(crate, anchor, name)` / `(crate, anchor)` where `anchor` is the innermost
    /// enclosing `E_BLOCK` or `MOD` (`NONE` for crate root).
    pub(super) scoped_ren: concorde_cpu::FxMap<(u16, u32, u32), Vec<u32>>,
    pub(super) scoped_plain: concorde_cpu::FxMap<(u16, u32, u32), Vec<u32>>,
    pub(super) scoped_globs: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// Glob leaves indexed by `(crate, trailing_mod_name_sym)` (`NONE` for crate root) for O(1) qualified-path globs.
    pub(super) globs_by_mod: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// Declared live `mod <name>` items indexed by `(crate, parent_mod_sym, name)` (`NONE` for crate root).
    pub(super) submods: concorde_cpu::FxSet<(u16, u32, u32)>,
    /// `E_BLOCK` nodes directly containing at least one `USE_TREE` or `extern crate` alias.
    pub(super) block_anchors: concorde_cpu::FxSet<u32>,
    /// `extern crate name as alias;` items: `(crate, alias) -> [(anchor, source_name)]` (`anchor == NONE` for root).
    pub(super) externs: concorde_cpu::FxMap<(u16, u32), super::SmallBuf<(u32, u32), 1>>,
    /// All alias symbol names introduced by `use ... as alias;` across loaded crates.
    pub(super) alias_names: concorde_cpu::FxSet<u32>,
    /// `#[macro_use] extern crate name;` declarations by crate, in declaration order.
    pub(super) macro_use_externs: concorde_cpu::FxMap<u16, Vec<MacroUseExtern>>,
    /// Candidates collected ahead by `kill_scan` over `upto..ahead`.
    ahead: usize,
    cands: Vec<u32>,
    /// Preloaded submodule ranges (`lo..hi`) linked after `upto` moved past them.
    relink: Vec<(usize, usize)>,
}

impl Renames {
    /// Whether any block has `use`s: no need to ask `is_anchor` otherwise. (A node that came after the snapshot may be
    /// in a block of the snapshot: the body of a function in a `const _: () = { .. }`.)
    #[inline]
    pub(super) fn has_anchors(&self) -> bool {
        !self.block_anchors.is_empty() || self.before.as_ref().is_some_and(|b| !b.saved.anchors.is_empty())
    }

    /// Whether `node` is an `E_BLOCK` with `use`s of its own.
    pub(super) fn is_anchor(&self, node: u32) -> bool {
        match &self.before {
            Some(b) if (node as usize) < b.len => b.saved.anchors.binary_search(&node).is_ok(),
            _ => self.block_anchors.contains(&node),
        }
    }

    pub(super) fn is_alias(&self, name: u32) -> bool {
        let old = self.before.as_ref().map_or(&[][..], |b| &b.saved.aliases);
        self.alias_names.contains(&name) || old.binary_search(&name).is_ok()
    }
}

impl Expander {
    /// Whether `Renames` has not yet scanned any nodes (`ex.start()` initial fused scan).
    pub(in crate::driver) fn renames_upto_is_zero(&self) -> bool {
        let r = self.renames.read().unwrap_or_else(|e| e.into_inner());
        r.upto == 0 && r.ahead == 0
    }

    /// Records newly linked, cfg-evaluated submodule ranges so `with_renames` indexes their items if the scan already
    /// moved past them before their `mod name;` declaration linked them.
    pub(in crate::driver) fn note_linked_uses(&mut self, ranges: &[(usize, usize)]) {
        let r = self.renames.get_mut().unwrap_or_else(|e| e.into_inner());
        let scanned = r.upto.max(r.ahead);
        if scanned == 0 {
            return;
        }
        for &(lo, hi) in ranges {
            if lo < scanned {
                r.relink.push((lo, hi.min(scanned)));
            }
        }
    }

    /// Runs `f` with a shared read guard on an up-to-date `Renames` (write-locking only when the arena grew or a
    /// preloaded submodule file below `upto` was newly linked).
    pub(super) fn with_renames<T>(&self, f: impl FnOnce(&Renames) -> T) -> T {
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

    /// Runs `f` under a single shared read guard on an up-to-date `Renames` so read-only parallel resolution batches
    /// can thread `&Renames` through `ResolveCtxMemo` with zero per-call `RwLock::read()` contention.
    pub(crate) fn with_renames_read<T>(&self, f: impl FnOnce(&Renames) -> T) -> T {
        self.with_renames(f)
    }

    /// Returns `(mod_rev, new_block_anchors)` after bringing `Renames` up to date, draining any pending block-local
    /// `use` anchors so `attr_scan` only rechecks affected `E_BLOCK`s instead of rescanning the entire arena.
    pub(in crate::driver) fn take_attr_scan_state(&self) -> (u64, Vec<u32>) {
        let (mod_rev, has_blocks) = self.with_renames_read(|r| (r.mod_rev, !r.block_use_anchors.is_empty()));
        if !has_blocks {
            return (mod_rev, Vec::new());
        }
        let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
        (r.mod_rev, std::mem::take(&mut r.block_use_anchors))
    }

    /// Scans any newly added (or newly linked) `EXTERN_CRATE`, `MOD`, and `USE_TREE` nodes into `self.renames`.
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
                    if matches!(a.kind(i), k::EXTERN_CRATE | k::MOD | USE_TREE)
                        && let Some(e) = self.extract_use(i, &mut memo)
                    {
                        self.insert_use(&mut r, e);
                    }
                }
            }
        }
        if r.upto < n {
            for i in std::mem::take(&mut r.cands) {
                if let Some(e) = self.extract_use(i as usize, &mut memo) {
                    self.insert_use(&mut r, e);
                }
            }
            let from = r.upto.max(r.ahead);
            for i in from..n {
                if matches!(a.kind(i), k::EXTERN_CRATE | k::MOD | USE_TREE)
                    && let Some(e) = self.extract_use(i, &mut memo)
                {
                    self.insert_use(&mut r, e);
                }
            }
        }
        r.upto = r.upto.max(n);
        r.ahead = r.ahead.max(r.upto);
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
                    let cached = memo.get(&p).copied().or_else(|| {
                        if !cache_file {
                            return None;
                        }
                        let v = self.use_walk_raw(p, memo, false);
                        memo.insert(p, v);
                        Some(v)
                    });
                    if let Some((cr, _, _)) = cached {
                        return (cr, anchor, mod_node);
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

    /// Extracts active `#[macro_use]` / `#[macro_use(a, b)]` (including through `#[cfg_attr]`) on `EXTERN_CRATE` node
    /// `i`: `None` if absent, `Some(None)` for unfiltered `#[macro_use]`, or `Some(Some(names))` for an explicit list.
    fn extern_macro_use(&self, i: usize) -> Option<Option<Vec<u32>>> {
        let a = &self.arena;
        let t = &self.toks;
        let (mut found, mut all, mut names) = (false, false, Vec::new());
        for c in a.children(i) {
            if a.kind(c) != k::ATTR {
                break;
            }
            if a.flags(c) & 1 != 0 || self.dead[c] != 0 {
                continue;
            }
            self.for_each_attr_effective(c, |lo, hi| {
                if lo < hi && t.kind[lo] == kind::IDENT && t.aux[lo] == self.names.macro_use {
                    found = true;
                    if lo + 1 >= hi {
                        all = true;
                    } else if kind::is_open(t.kind[lo + 1]) {
                        for k in (lo + 2)..hi.saturating_sub(1) {
                            if t.kind[k] == kind::IDENT {
                                let s = t.aux[k];
                                if !names.contains(&s) {
                                    names.push(s);
                                }
                            }
                        }
                    }
                }
            });
        }
        if !found {
            None
        } else if all {
            Some(None)
        } else {
            Some(Some(names))
        }
    }

    /// Read-only extraction of one `EXTERN_CRATE`, `MOD`, or `USE_TREE` node (safe to run in parallel across chunks).
    fn extract_use(
        &self,
        i: usize,
        memo: &mut concorde_cpu::FxMap<u32, (Option<u16>, u32, u32)>,
    ) -> Option<UseEntry> {
        let a = &self.arena;
        let kd = a.kind(i);
        let walk = |this: &Self, memo: &mut _| {
            let (cr, anc, mn) = this.use_walk_raw(i as u32, memo, true);
            cr.map(|c| (c, anc, mn))
        };
        if kd == k::EXTERN_CRATE {
            if self.is_dead(i) {
                return None;
            }
            let alias = a.children(i).find(|&c| a.kind(c) == NAME).map_or(NONE, |c| a.payload[c]);
            let macro_use_node = if self.extern_macro_use(i).is_some() { i as u32 } else { NONE };
            if alias == NONE && macro_use_node == NONE {
                return None;
            }
            let (cr, anchor, _) = walk(self, memo)?;
            return Some(UseEntry::Extern { cr, anchor, alias, target: a.payload[i], macro_use_node });
        }
        if kd == k::MOD {
            if self.is_dead(i) || a.payload[i] == NONE {
                return None;
            }
            let (cr, anchor, parent_mn) = walk(self, memo)?;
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
            let (cr, anchor, mn) = walk(self, memo)?;
            let mod_sym = if mn == NONE { NONE } else { a.payload[mn as usize] };
            return Some(UseEntry::Glob { cr, anchor, mod_sym, node: i as u32 });
        }
        if a.payload[i] != NONE {
            let (cr, anchor, _) = walk(self, memo)?;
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
        let (cr, anchor, _) = walk(self, memo)?;
        Some(UseEntry::Plain { cr, anchor, name, node: i as u32 })
    }

    /// Pre-reserves `Renames` hash maps from exact batch counts and commits every extracted `UseEntry`, avoiding
    /// repeated serial rehashes on large `rustc`-scale crate graphs (`100k+` `use` / `mod` entries).
    fn insert_uses_batch(&self, r: &mut Renames, batches: Vec<Vec<UseEntry>>) {
        let (mut n_plain, mut n_ren, mut n_glob, mut n_mod) = (0usize, 0usize, 0usize, 0usize);
        for batch in &batches {
            for e in batch {
                match e {
                    UseEntry::Plain { .. } => n_plain += 1,
                    UseEntry::Renamed { .. } => n_ren += 1,
                    UseEntry::Glob { .. } => n_glob += 1,
                    UseEntry::Mod { .. } => n_mod += 1,
                    UseEntry::Extern { .. } => {}
                }
            }
        }
        if n_plain > 0 {
            r.plain.reserve(n_plain / 2);
            r.scoped_plain.reserve(n_plain);
        }
        if n_ren > 0 {
            r.map.reserve(n_ren);
            r.scoped_ren.reserve(n_ren);
            r.alias_names.reserve(n_ren);
        }
        if n_glob > 0 {
            r.scoped_globs.reserve(n_glob);
            r.globs_by_mod.reserve(n_glob);
        }
        if n_mod > 0 {
            r.submods.reserve(n_mod);
        }
        for batch in batches {
            for e in batch {
                self.insert_use(r, e);
            }
        }
    }

    /// Commits one extracted `UseEntry` into `Renames`.
    fn insert_use(&self, r: &mut Renames, e: UseEntry) {
        let record_anchor = |r: &mut Renames, anchor: u32| {
            if anchor != NONE && self.arena.kind(anchor as usize) == k::E_BLOCK {
                r.block_anchors.insert(anchor);
                r.block_use_anchors.push(anchor);
            } else {
                r.mod_rev += 1;
            }
            r.rev += 1;
        };
        match e {
            UseEntry::Extern { cr, anchor, alias, target, macro_use_node } => {
                if alias != NONE {
                    r.externs.entry((cr, alias)).or_default().push((anchor, target));
                }
                if macro_use_node != NONE
                    && let Some(filter) = self.extern_macro_use(macro_use_node as usize)
                {
                    let entry = r.macro_use_externs.entry(cr).or_default();
                    if !entry.iter().any(|x| x.node == macro_use_node) {
                        entry.push(MacroUseExtern { node: macro_use_node, anchor, target, filter });
                    }
                }
                record_anchor(r, anchor);
            }
            UseEntry::Mod { cr, parent_mod_sym, name } => {
                if r.submods.insert((cr, parent_mod_sym, name)) {
                    r.rev += 1;
                    r.mod_rev += 1;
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

    /// What a snapshot keeps of the index (`SavedUses`).
    pub fn saved_uses(&self) -> SavedUses {
        let a = &self.arena;
        self.with_renames(|r| {
            let old = r.before.as_deref();
            let mut of: Vec<Vec<u32>> = vec![vec![]; self.crates.len()];
            for (c, list) in of.iter_mut().enumerate() {
                list.extend_from_slice(old.map_or(&[], |b| b.saved.nodes_of(c)));
            }
            for i in old.map_or(0, |b| b.len)..a.len().min(self.dead.len()) {
                if matches!(a.kind(i), k::EXTERN_CRATE | k::MOD) && !self.is_dead(i) {
                    of[self.crate_of(i as u32) as usize].push(i as u32);
                }
            }
            for by_name in [&r.map, &r.plain] {
                let mut lists: Vec<_> = by_name.iter().collect();
                lists.sort_unstable_by_key(|l| l.0);
                lists.iter().for_each(|((c, _), l)| of[*c as usize].extend_from_slice(l));
            }
            r.globs.iter().for_each(|(c, l)| of[*c as usize].extend_from_slice(l));
            let sorted = |new: &concorde_cpu::FxSet<u32>, old: &[u32]| {
                let mut all: Vec<u32> = new.iter().chain(old).copied().collect();
                all.sort_unstable();
                all.dedup();
                all
            };
            let mut ends = vec![];
            let mut nodes = vec![];
            for list in of {
                nodes.extend(list);
                ends.push(nodes.len() as u32);
            }
            let aliases = sorted(&r.alias_names, old.map_or(&[], |b| &b.saved.aliases));
            let anchors = sorted(&r.block_anchors, old.map_or(&[], |b| &b.saved.anchors));
            SavedUses { nodes, ends, aliases, anchors }
        })
    }

    /// Has the index of the nodes there are, those of a snapshot, made from `saved` when something asks for it, crate
    /// by crate: few programs ask for any (`thread_local!` does).
    pub(in crate::driver) fn restore_uses(&mut self, saved: SavedUses) {
        let len = self.arena.len().min(self.dead.len());
        let tables = saved.ends.iter().map(|_| Default::default()).collect();
        let before = Some(Box::new(Before { len, saved, tables }));
        self.renames = std::sync::RwLock::new(Renames { upto: len, ahead: len, before, ..Default::default() });
    }

    /// The tables that may have entries of crate `cr`: the one of a snapshot, and `r` with those that came later.
    pub(super) fn uses_of<'r>(&self, r: &'r Renames, cr: u16) -> impl Iterator<Item = &'r Renames> {
        let old = r.before.as_deref().filter(|b| (cr as usize) < b.tables.len());
        let old = old.map(|b| {
            &**b.tables[cr as usize].get_or_init(|| {
                let _span = concorde_cpu::trace::span("pack: the uses of a crate");
                let (mut t, mut memo) = (Box::<Renames>::default(), Default::default());
                for e in b.saved.nodes_of(cr as usize).iter().filter_map(|&i| self.extract_use(i as usize, &mut memo)) {
                    self.insert_use(&mut t, e);
                }
                t
            })
        });
        old.into_iter().chain(std::iter::once(r))
    }

    /// Commits all reachable `EXTERN_CRATE`/`MOD`/`USE_TREE` candidates collected during the initial `ex.start()`
    /// `kill_scan` (crate roots + linked submodule waves), advancing `r.ahead` so `prescan_uses` never re-sweeps
    /// the entire loaded arena.
    pub(in crate::driver) fn record_initial_uses(&self, hi: usize, uses: Vec<u32>) {
        if hi == 0 || hi > self.arena.len().min(self.dead.len()) {
            return;
        }
        let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
        if r.upto == 0 && r.ahead == 0 {
            r.cands.extend(uses);
            r.ahead = hi;
        }
    }

    /// Feeds `EXTERN_CRATE`, `MOD`, and `USE_TREE` candidates already collected during `kill_scan` over contiguous
    /// range `lo..hi` straight into `renames`, advancing `r.ahead` so `prescan_uses` / `scan_uses_write` never rescan.
    pub(in crate::driver) fn record_scanned_uses(&self, lo: usize, hi: usize, uses: Vec<u32>) {
        if hi <= lo || hi > self.arena.len().min(self.dead.len()) {
            return;
        }
        let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
        if lo == r.upto.max(r.ahead) {
            r.cands.extend(uses);
            r.ahead = hi;
        }
    }

    /// Finds and extracts, on the pool, unscanned `EXTERN_CRATE`/`MOD`/`USE_TREE` nodes and large queued batches,
    /// committing them into `renames` so parallel resolution workers never serialize on `renames.write()`.
    pub(crate) fn prescan_uses(&self) {
        let n = self.arena.len().min(self.dead.len());
        {
            let r = self.renames.read().unwrap_or_else(|e| e.into_inner());
            if r.upto >= n && r.relink.is_empty() && r.cands.is_empty() {
                return;
            }
        }
        let (pending_cands, relink_chunks, start) = {
            let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
            let cands = if r.cands.len() >= 1024 { std::mem::take(&mut r.cands) } else { Vec::new() };
            let relink_nodes: usize = r.relink.iter().map(|&(lo, hi)| hi.saturating_sub(lo)).sum();
            let relink_chunks = if relink_nodes >= PRESCAN_MIN {
                let limit = r.upto.max(r.ahead).min(n);
                let mut ch = Vec::new();
                for (lo, hi) in std::mem::take(&mut r.relink) {
                    let mut a = lo;
                    let end = hi.min(limit);
                    while a < end {
                        ch.push((a, (a + PRESCAN_CHUNK).min(end)));
                        a += PRESCAN_CHUNK;
                    }
                }
                ch
            } else {
                Vec::new()
            };
            let start = r.upto.max(r.ahead);
            (cands, relink_chunks, start)
        };
        if !relink_chunks.is_empty() {
            let a = &self.arena;
            let extracted = self.par_map_blocks(relink_chunks.len(), 1, 256, |ch| {
                let (lo, hi) = relink_chunks[ch];
                let mut memo = Default::default();
                let mut out = Vec::new();
                scan_use_kinds(&a.head[lo..hi], |off| {
                    if let Some(u) = self.extract_use(lo + off, &mut memo) {
                        out.push(u);
                    }
                });
                out
            });
            let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
            self.insert_uses_batch(&mut r, extracted);
        }
        if !pending_cands.is_empty() {
            const CAND_CHUNK: usize = 512;
            let extracted = self.par_map_blocks(pending_cands.len().div_ceil(CAND_CHUNK), 1, 256, |ch| {
                let lo = ch * CAND_CHUNK;
                let hi = (lo + CAND_CHUNK).min(pending_cands.len());
                let mut memo = Default::default();
                pending_cands[lo..hi].iter().filter_map(|&i| self.extract_use(i as usize, &mut memo)).collect::<Vec<_>>()
            });
            let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
            self.insert_uses_batch(&mut r, extracted);
            r.upto = r.upto.max(start);
        }
        if n >= start + PRESCAN_MIN {
            let a = &self.arena;
            let found = self.par_map_blocks((n - start).div_ceil(PRESCAN_CHUNK), 1, 256, |ch| {
                let lo = start + ch * PRESCAN_CHUNK;
                let hi = (lo + PRESCAN_CHUNK).min(n);
                let mut memo = Default::default();
                let mut out = Vec::new();
                scan_use_kinds(&a.head[lo..hi], |off| {
                    if let Some(u) = self.extract_use(lo + off, &mut memo) {
                        out.push(u);
                    }
                });
                out
            });
            let mut r = self.renames.write().unwrap_or_else(|e| e.into_inner());
            let mut memo = Default::default();
            for i in std::mem::take(&mut r.cands) {
                if let Some(e) = self.extract_use(i as usize, &mut memo) {
                    self.insert_use(&mut r, e);
                }
            }
            self.insert_uses_batch(&mut r, found);
            r.upto = r.upto.max(n);
            r.ahead = r.ahead.max(n);
        }
        self.with_renames(|_| ());
    }
}

/// Whether any of the 16 `head` words at `heads[off..off + 16]` has AST kind in `{MOD(2), EXTERN_CRATE(4), USE_TREE(6)}`.
#[inline(always)]
fn has_use_kind_16(heads: &[u32], off: usize, neon: bool) -> bool {
    const _: () = assert!(k::MOD == 2 && k::EXTERN_CRATE == 4 && USE_TREE == 6);
    #[cfg(target_arch = "aarch64")]
    if neon {
        use std::arch::aarch64::*;
        // SAFETY: caller guarantees `off + 16 <= heads.len()` and NEON is verified.
        unsafe {
            let p = heads.as_ptr().add(off);
            let v_lo16 = vdupq_n_u32(0xFFFF);
            let v_2 = vdupq_n_u32(2);
            let v_4 = vdupq_n_u32(4);
            let v_1 = vdupq_n_u32(1);
            let mut acc = vdupq_n_u32(0);
            for lane_off in (0..16).step_by(4) {
                let kd = vandq_u32(vld1q_u32(p.add(lane_off)), v_lo16);
                // `kd in {2, 4, 6}` iff `(kd - 2) <=u 4` AND `(kd & 1) == 0`.
                let hit = vbicq_u32(vcleq_u32(vsubq_u32(kd, v_2), v_4), vtstq_u32(kd, v_1));
                acc = vorrq_u32(acc, hit);
            }
            return vmaxvq_u32(acc) != 0;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = neon;
    let mut any = false;
    for &h in &heads[off..off + 16] {
        any |= matches!((h & 0xFFFF) as u16, k::EXTERN_CRATE | k::MOD | USE_TREE);
    }
    any
}

/// Calls `on_hit(off)` for every `off` in `0..heads.len()` whose kind is `MOD | EXTERN_CRATE | USE_TREE`, skipping
/// clean 16-node blocks via AArch64 NEON.
#[inline]
fn scan_use_kinds(heads: &[u32], mut on_hit: impl FnMut(usize)) {
    let len = heads.len();
    let neon = concorde_cpu::Capabilities::global().has_neon();
    let mut off = 0usize;
    while off < len {
        while off + 16 <= len && !has_use_kind_16(heads, off, neon) {
            off += 16;
        }
        let end = (off + 16).min(len);
        while off < end {
            if matches!((heads[off] & 0xFFFF) as u16, k::EXTERN_CRATE | k::MOD | USE_TREE) {
                on_hit(off);
            }
            off += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave140_scan_use_kinds_neon_matches_scalar_across_lanes_and_boundaries() {
        for n in 0..=67usize {
            let mut heads: Vec<u32> = (0..n).map(|i| ((i as u32) << 16) | ((i % 13) as u32)).collect();
            let mut got = Vec::new();
            scan_use_kinds(&heads, |off| got.push(off));
            let expected: Vec<usize> = heads
                .iter()
                .enumerate()
                .filter(|(_, h)| matches!((**h & 0xFFFF) as u16, k::EXTERN_CRATE | k::MOD | USE_TREE))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(got, expected, "n={n}");
            // Verify negative boundaries (0, 1, 3, 5, 7, 8) never false-positive.
            for (i, h) in heads.iter_mut().enumerate() {
                *h = (0xCAFE << 16) | [0u32, 1, 3, 5, 7, 8][i % 6];
            }
            got.clear();
            scan_use_kinds(&heads, |off| got.push(off));
            assert!(got.is_empty(), "unexpected hit on non-use kinds n={n}");
        }
    }
}
