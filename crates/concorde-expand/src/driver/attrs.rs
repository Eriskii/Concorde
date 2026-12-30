//! Attribute macros on items and custom derives, for both kinds of macro that have them: the attribute and derive
//! rules of a `macro_rules!` (`macro_attr`, `macro_derive`: `attr(args) {body} => ..`, `derive() {body} => ..`,
//! compiled as macros of their own, `compile::compile_macro`) and proc macros (`crate::procmacro`).
//!
//! * The scan queues every item with an attribute whose path ends in the name of an attribute macro (`attr_scan`;
//!   nothing when no such name exists, as in a build of std). A round expands them first (`expand_attrs`): the first
//!   attribute that resolves to an attribute macro (`attr_macro_of`) is the invocation, the item's insides are marked
//!   dead, and the output replaces the item (its expansion has the macro's id; the splice reads that as "replaced").
//!   Derives written before that attribute expand first, on the item with the attribute still on it (rustc's order):
//!   their output, then the attribute's, is the item's expansion, and the attribute's input lacks them.
//! * Derives: an item whose derive list names a custom derive (`custom_derives_of`) gets the builtin derives' output
//!   followed by each custom derive's output, in list order, as one expansion of the item (`custom_derives`).
//! * A `macro_rules!` attribute or derive is matched against the normalized input `( args ) { item }`
//!   (`attr_input`): the attribute's arguments (none for a derive) and the item without that attribute (a derive's
//!   item configured as rustc's `cfg_eval` does, without its `#[derive]`s; `pm_configured`). The input tokens are
//!   dropped once the output is written (it moves down over them), so the round's outputs stay contiguous.
//! * **Statement position.** On an item inside a block (or among the statements a macro's output or an attribute's
//!   output made: `stmt_position`) the output is a list of statements (`Out::stmts`), parsed with
//!   `ENTRY_STMTS`: `#[attr] struct S;` in `fn main` may expand to `println!(..);`. Its roots hang off the item as a
//!   body macro's do off its node; the splice and the checker's flattener put them where the item was (an
//!   attribute's) or after it (a derive's).
//!
//! The entry points other kinds of attribute macro can share: `attr_macro_of` (what an item's attribute invokes),
//! `stmt_position`, and `Out::stmts` for an output that holds statements.

use super::*;
use crate::builtins::{Call, split_commas};
use crate::procmacro::{ATTR, DERIVE, Piece};

/// Node kinds an attribute macro may stand on (items of modules, blocks, impls, traits and extern blocks).
pub(crate) const fn is_item_kind(kd: u16) -> bool {
    kd >= k::MOD && kd <= k::MACRO2 && kd != k::FILE
}

const fn attr_scan_kind_mask() -> [u64; 4] {
    let mut m = [0u64; 4];
    let mut kd = 0u16;
    while kd < 255 {
        if is_item_kind(kd) || kd == k::ATTR {
            m[(kd >> 6) as usize] |= 1u64 << (kd & 63);
        }
        kd += 1;
    }
    m
}

/// The macro an attribute or a derive names.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Custom {
    /// The attribute or derive rules of a `macro_rules!`: the macro they were compiled to (`MacroInfo::attr`,
    /// `MacroInfo::derive`).
    Rules(u32),
    /// A proc macro of a stub crate (its stub macro).
    Pm(u32),
}

impl Expander {
    /// Whether an attribute whose path ends in `name` may invoke an attribute macro.
    pub(super) fn attr_name(&self, name: u32) -> bool {
        self.attr_rule_names.contains(&name) || self.pm.as_ref().is_some_and(|p| p.attr_names.contains(&name))
    }

    /// Whether `name` may invoke an attribute macro directly or through a `use ... as alias;` rename.
    pub(super) fn attr_name_or_alias(
        &self,
        name: u32,
        memo: Option<&super::scope::ResolveCtxMemo<'_>>,
    ) -> bool {
        self.attr_name(name)
            || memo
                .and_then(|m| m.is_use_alias(name))
                .unwrap_or_else(|| self.is_use_alias(name))
    }

    /// Whether a derive path ending in `name` may name a custom derive.
    fn derive_name(&self, name: u32) -> bool {
        self.derive_rule_names.contains(&name) || self.pm.as_ref().is_some_and(|p| p.derive_names.contains(&name))
    }

    pub(super) fn any_attr_names(&self) -> bool {
        !self.attr_rule_names.is_empty() || self.pm.as_ref().is_some_and(|p| !p.attr_names.is_empty())
    }

    pub(crate) fn any_derive_names(&self) -> bool {
        !self.derive_rule_names.is_empty() || self.pm.as_ref().is_some_and(|p| !p.derive_names.is_empty())
    }

    /// Fast pre-filter for `k::ATTR` node `c`: rejects single-segment outer attributes (`#[inline]`, `#[doc = ..]`,
    /// `#[allow(..)]`, `#[derive(..)]`) in 2 instructions before scanning all tokens inside the attribute.
    #[inline]
    pub(super) fn attr_maybe_matches(&self, c: usize, pred: impl Fn(u32) -> bool) -> bool {
        let a = &self.arena;
        let (tlo, thi) = (a.tok_lo[c] as usize, (a.tok_hi[c] as usize).min(self.toks.len()));
        if a.flags(c) & 1 == 0
            && tlo + 2 < thi
            && self.toks.kind[tlo + 2] == kind::IDENT
            && (tlo + 3 >= thi
                || !(self.toks.kind[tlo + 3] == kind::PUNCT && self.toks.aux[tlo + 3] == b':' as u32))
        {
            let head = self.toks.aux[tlo + 2];
            head == self.names.cfg_attr || pred(head)
        } else {
            (tlo..thi).any(|i| self.toks.kind[i] == kind::IDENT && pred(self.toks.aux[i]))
        }
    }

    /// Bitmask bit for built-in derive helper attribute names (`#[default]`, `#[pointee]`, `#[coerce_shared]`).
    #[inline]
    fn builtin_helper_bit(name: &[u8]) -> u8 {
        match name {
            b"default" => 1 << 0,
            b"pointee" => 1 << 1,
            b"coerce_shared" => 1 << 2,
            _ => 0,
        }
    }

    /// Bitmask bit for built-in derives that register helper attributes (`Default`, `CoercePointee`, `CoerceShared`).
    #[inline]
    fn builtin_derive_helper_bit(derive: &str) -> u8 {
        match derive {
            "Default" => 1 << 0,
            "CoercePointee" => 1 << 1,
            "CoerceShared" => 1 << 2,
            _ => 0,
        }
    }

    /// Walks up `n`'s enclosing expansion chain (`FILE`, `ITEM_LIST`, `MACRO_CALL`, and expanded items), returning
    /// `true` if `pred` holds on any ancestor item.
    fn any_expanded_ancestor(&self, n: usize, pred: impl Fn(u32) -> bool) -> bool {
        let mut cur = self.arena.parent[n];
        for _ in 0..64 {
            if cur == NONE {
                break;
            }
            if pred(cur) {
                return true;
            }
            match self.arena.kind(cur as usize) {
                k::FILE | k::ITEM_LIST | k::MACRO_CALL => {}
                kd if is_item_kind(kd) && self.exp_of.contains_key(&cur) => {}
                _ => break,
            }
            cur = self.arena.parent[cur as usize];
        }
        false
    }

    /// Whether bare attribute name `sym` is an inert derive-helper attribute in scope on item `n`
    /// (registered by a built-in or custom `#[derive(...)]` on `n`, or inherited from an ancestor item whose derives
    /// already expanded before an attribute macro on that ancestor — e.g. `#[derive(Default)] #[pin_project] enum`).
    pub(crate) fn is_derive_helper_of(
        &self,
        n: usize,
        sym: u32,
        mut memo: Option<&mut super::scope::ResolveCtxMemo<'_>>,
    ) -> bool {
        let builtin_bit = Self::builtin_helper_bit(self.syms.text(&self.src, sym));
        if builtin_bit != 0
            && ((!self.builtin_item_helpers.is_empty()
                && self.any_expanded_ancestor(n, |cur| {
                    self.builtin_item_helpers.get(&cur).is_some_and(|&bits| bits & builtin_bit != 0)
                }))
                || crate::derive::derive_list(self, n)
                    .iter()
                    .any(|(d, _)| Self::builtin_derive_helper_bit(d.as_str()) & builtin_bit != 0))
        {
            return true;
        }
        let Some(pm) = self.pm.as_ref() else { return false };
        if !pm.helper_names.contains(&sym) {
            return false;
        }
        // 1. Helpers inherited from an ancestor item whose `derives_before` already expanded before an attribute macro.
        if !pm.item_helpers.is_empty()
            && self.any_expanded_ancestor(n, |cur| pm.item_helpers.get(&cur).is_some_and(|hs| hs.contains(&sym)))
        {
            return true;
        }
        // 2. Helpers declared by any custom derive on item `n` itself.
        for (_, custom, _) in self.custom_derives_of_with(n, memo.as_deref_mut()) {
            if let Custom::Pm(m) = custom
                && let Some(info) = self.macros.get(m as usize)
                && pm.decl_helpers.get(&(info.crate_id, info.name)).is_some_and(|hs| hs.contains(&sym))
            {
                return true;
            }
        }
        false
    }

    /// Saves all derive-helper attributes registered by `item`'s built-in (`Default` -> `default`, `CoercePointee` ->
    /// `pointee`, `CoerceShared` -> `coerce_shared`) and custom derives before `derives_before` strips those
    /// `#[derive(...)]` attributes ahead of a following attribute macro, so items emitted by that attribute macro
    /// still treat them as inert derive helpers rather than unknown attributes or attribute macro calls.
    pub(crate) fn record_derive_helpers(&mut self, item: u32) {
        let mut builtin_bits = 0u8;
        for (d, _) in crate::derive::derive_list(self, item as usize) {
            builtin_bits |= Self::builtin_derive_helper_bit(d.as_str());
        }
        if builtin_bits != 0 {
            *self.builtin_item_helpers.entry(item).or_default() |= builtin_bits;
        }
        if !self.pm.as_ref().is_some_and(|p| !p.helper_names.is_empty()) {
            return;
        }
        let mut syms: Vec<u32> = Vec::new();
        for (_, custom, _) in self.custom_derives_of(item as usize) {
            if let Custom::Pm(m) = custom
                && let Some(info) = self.macros.get(m as usize)
                && let Some(pm) = self.pm.as_ref()
                && let Some(hs) = pm.decl_helpers.get(&(info.crate_id, info.name))
            {
                for &s in hs {
                    if !syms.contains(&s) {
                        syms.push(s);
                    }
                }
            }
        }
        if !syms.is_empty()
            && let Some(pm) = self.pm.as_mut()
        {
            let entry = pm.item_helpers.entry(item).or_default();
            for s in syms {
                if !entry.contains(&s) {
                    entry.push(s);
                }
            }
        }
    }

    /// The first attribute of item `n` that invokes an attribute macro: `(attribute node, macro, the content's token
    /// range)`.
    pub(crate) fn attr_macro_of(&self, n: usize) -> Option<(u32, Custom, (usize, usize))> {
        self.attr_macro_of_with(n, None)
    }

    pub(crate) fn attr_macro_of_with(
        &self,
        n: usize,
        mut memo: Option<&mut super::scope::ResolveCtxMemo<'_>>,
    ) -> Option<(u32, Custom, (usize, usize))> {
        let a = &self.arena;
        if a.size[n] <= 1 {
            return None;
        }
        let mut found = None;
        for c in a.children(n) {
            if a.kind(c) != k::ATTR {
                break;
            }
            if a.flags(c) & 1 != 0 || self.dead[c] != 0 {
                continue;
            }
            if !self.attr_maybe_matches(c, |s| self.attr_name_or_alias(s, memo.as_deref())) {
                continue;
            }
            self.for_each_attr_effective(c, |lo, hi| {
                if found.is_some() {
                    return;
                }
                let (segs, global, _) = self.pm_attr_path(lo, hi);
                let Some(&(last, _)) = segs.last() else { return };
                if !self.attr_name_or_alias(last, memo.as_deref()) {
                    return;
                }
                if segs.len() == 1 && !global && self.is_derive_helper_of(n, last, memo.as_deref_mut()) {
                    return;
                }
                let Some(m) = (match memo.as_deref_mut() {
                    Some(m) => self.resolve_path_memo(n as u32, &segs, global, m),
                    None => self.resolve_path(n as u32, &segs, global),
                }) else {
                    return;
                };
                if self.pm_decl_ref(m).is_some_and(|d| d.kind == ATTR) {
                    found = Some((c as u32, Custom::Pm(m), (lo, hi)));
                } else if self.macros[m as usize].attr != NONE {
                    found = Some((c as u32, Custom::Rules(self.macros[m as usize].attr), (lo, hi)));
                }
            });
            if found.is_some() {
                return found;
            }
        }
        None
    }

    /// Whether item `n` stands among statements: in a block, among the statements a body macro's output made, or
    /// among those an attribute or derive on an item in statement position made (their roots hang off that item).
    /// Its attribute macros and custom derives then expand to statements.
    pub(crate) fn stmt_position(&self, n: usize) -> bool {
        let p = self.arena.parent[n];
        if p == NONE {
            return false;
        }
        match self.arena.kind(p as usize) {
            k::E_BLOCK | k::E_MACRO | k::STMT_MACRO => true,
            kd => is_item_kind(kd) && self.exp_of.contains_key(&p),
        }
    }

    /// Queues the items among the node ranges just scanned that carry an attribute macro (`kill_scan`). When the
    /// names of attribute macros grew since the last scan (a `macro_rules!` with attribute rules was defined), every
    /// node scanned so far is looked at again: an exported macro may be used by path before its definition.
    pub(crate) fn attr_scan(&mut self, ranges: &[(usize, usize)]) {
        if !self.any_attr_names() {
            return;
        }
        let names = self.attr_rule_names.len();
        let (uses_rev, _) = self.take_attr_scan_state();
        let len = self.arena.len();
        let floor = self.attr_scan_floor.min(len);
        let all = [(floor, len)];
        let ranges = if names != self.attr_names_scanned || uses_rev != self.attr_uses_rev {
            &all[..]
        } else {
            ranges
        };
        self.attr_names_scanned = names;
        self.attr_uses_rev = uses_rev;
        self.attr_scan_ranges(ranges);
    }

    /// Targeted attribute-macro rescan for `E_BLOCK` anchors that received new block-local `use`/`extern crate` items
    /// (plus any macro expansions rooted inside those blocks), avoiding a full-arena scan on every body macro round.
    pub(crate) fn attr_scan_blocks(&mut self, anchors: &[u32]) {
        if !self.any_attr_names() || anchors.is_empty() {
            return;
        }
        let len = self.arena.len();
        let mut seen = concorde_cpu::FxSet::default();
        let mut queue: Vec<(usize, usize)> = Vec::with_capacity(anchors.len());
        for &anc in anchors {
            let lo = anc as usize;
            if lo < len && seen.insert(anc) {
                queue.push((lo, self.arena.end(lo).min(len)));
            }
        }
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(queue.len());
        let mut seen_exp = concorde_cpu::FxSet::default();
        while let Some((lo, hi)) = queue.pop() {
            if hi <= lo {
                continue;
            }
            ranges.push((lo, hi));
            // Also include any prior macro expansions attached to nodes inside `lo..hi`.
            if !self.exp_of.is_empty() {
                for i in lo..hi {
                    if let Some(&exp_idx) = self.exp_of.get(&(i as u32))
                        && seen_exp.insert(exp_idx)
                    {
                        let root = self.expansions[exp_idx as usize].root;
                        let mut cur = root as usize;
                        while cur < len && self.arena.parent[cur] == i as u32 {
                            let end = self.arena.end(cur).min(len);
                            if end <= cur {
                                break;
                            }
                            queue.push((cur, end));
                            cur = end;
                        }
                    }
                }
            }
        }
        if !ranges.is_empty() {
            self.attr_scan_ranges(&ranges);
        }
    }

    fn attr_scan_ranges(&mut self, ranges: &[(usize, usize)]) {
        let len = self.arena.len();
        const CHUNK: usize = 8192;
        let mut chunks: Vec<(usize, usize)> = vec![];
        for &(lo, hi) in ranges {
            let mut a = lo;
            let hi = hi.min(len);
            while a < hi {
                chunks.push((a, (a + CHUNK).min(hi)));
                a += CHUNK;
            }
        }
        if chunks.is_empty() {
            return;
        }
        if chunks.len() >= 4 {
            self.prescan_uses();
        }
        let neon = concorde_cpu::Capabilities::global().has_neon();
        const MASK_ATTR: [u64; 4] = attr_scan_kind_mask();
        const TBL_ATTR: [u8; 32] = super::merge::mask_to_lut32(MASK_ATTR);
        let slots = self.with_renames_read(|ren| {
            let scan_one =
                |memo: &mut super::scope::ResolveCtxMemo<'_>, (lo, hi): (usize, usize)| -> (Vec<u32>, Vec<u32>) {
                    let (mut found, mut targets) = (vec![], vec![]);
                    let pm_attrs = self.pm.as_ref().filter(|p| !p.attr_names.is_empty()).map(|p| &p.attr_names);
                    let a = &self.arena;
                    let heads = &a.head[lo..hi];
                    let hlen = heads.len();
                    let mut visit = |off: usize, kd: u16| {
                        let n = lo + off;
                        if is_item_kind(kd) {
                            // Outer `k::ATTR` children are strictly first on every item node (`AST.md`), so items
                            // without a leading `ATTR` child cannot carry an attribute macro.
                            if n + 1 >= a.len() || a.kind(n + 1) != k::ATTR || self.dead[n] != 0 {
                                return;
                            }
                            if self.attr_macro_of_with(n, Some(memo)).is_some() {
                                found.push(n as u32);
                            }
                        } else if kd == k::ATTR
                            && let Some(attr_names) = pm_attrs
                            && self.dead[n] == 0
                            && self.attr_maybe_matches(n, |s| {
                                attr_names.contains(&s) || memo.is_use_alias(s).unwrap_or(false)
                            })
                            && let Some(t) = self.pm_attr_target(n)
                            && self.pm_body_attr(t as usize).is_some_and(|b| b.0 == n as u32)
                        {
                            // An attribute proc macro on a statement or an expression: the body rounds run it with
                            // the macro calls, first (`calls.rs`).
                            targets.push(t);
                        }
                    };
                    let mut off = 0usize;
                    #[cfg(target_arch = "aarch64")]
                    if neon {
                        while off + 16 <= hlen {
                            let mut bits = super::merge::scan_kind_hits_16(heads, off, &TBL_ATTR);
                            while bits != 0 {
                                let tz = bits.trailing_zeros();
                                bits &= !(0xFu64 << tz);
                                let o = off + (tz >> 2) as usize;
                                visit(o, (heads[o] & 0xFFFF) as u16);
                            }
                            off += 16;
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    let _ = (neon, &TBL_ATTR);
                    while off < hlen {
                        let kd = (heads[off] & 0xFFFF) as u16;
                        if kd < 256 && (MASK_ATTR[(kd >> 6) as usize] & (1u64 << (kd & 63))) != 0 {
                            visit(off, kd);
                        }
                        off += 1;
                    }
                    (found, targets)
                };
            if chunks.len() >= 4 {
                self.par_map_blocks_with(
                    chunks.len(),
                    1,
                    chunks.len() * 16,
                    || super::scope::ResolveCtxMemo::with_renames(ren),
                    |memo, c| scan_one(memo, chunks[c]),
                )
            } else {
                let mut memo = super::scope::ResolveCtxMemo::with_renames(ren);
                chunks.into_iter().map(|ch| scan_one(&mut memo, ch)).collect()
            }
        });
        let (mut found, mut targets) = (vec![], vec![]);
        for (f, t) in slots {
            found.extend(f);
            targets.extend(t);
        }
        self.commit_attr_scan(found, targets);
    }

    /// Fast path of [`attr_scan`](Self::attr_scan) when `scan_chunk` already collected every live `k::ATTR` node in
    /// the scanned ranges passing `attr_maybe_matches` (and no new `macro_attr` rules were compiled in this wave):
    /// checks only those candidate attributes instead of rescanning millions of arena nodes.
    pub(crate) fn attr_scan_cands(&mut self, cands: &[u32]) {
        if !self.any_attr_names() || cands.is_empty() {
            return;
        }
        let a = &self.arena;
        let pm_attrs = self.pm.as_ref().filter(|p| !p.attr_names.is_empty()).map(|p| &p.attr_names);
        let mut item_cands: Vec<u32> = vec![];
        let mut body_cands: Vec<u32> = vec![];
        let mut last_item: Option<u32> = None;
        for &c in cands {
            let ci = c as usize;
            if self.dead[ci] != 0 {
                continue;
            }
            let p = a.parent[ci];
            if a.flags(ci) & 1 == 0 && p != NONE && is_item_kind(a.kind(p as usize)) && self.dead[p as usize] == 0 {
                if last_item != Some(p) {
                    item_cands.push(p);
                    last_item = Some(p);
                }
            }
            if let Some(attr_names) = pm_attrs
                && self.attr_maybe_matches(ci, |s| attr_names.contains(&s) || self.is_use_alias(s))
            {
                body_cands.push(c);
            }
        }
        if item_cands.is_empty() && body_cands.is_empty() {
            return;
        }
        if item_cands.len() + body_cands.len() >= 4 {
            self.prescan_uses();
        }
        let (found, targets) = self.with_renames_read(|ren| {
            let mut memo = super::scope::ResolveCtxMemo::with_renames(ren);
            let mut found: Vec<u32> = vec![];
            for n in item_cands {
                if self.attr_macro_of_with(n as usize, Some(&mut memo)).is_some() {
                    found.push(n);
                }
            }
            let mut targets: Vec<u32> = vec![];
            for c in body_cands {
                if let Some(t) = self.pm_attr_target(c as usize)
                    && self.pm_body_attr(t as usize).is_some_and(|b| b.0 == c)
                {
                    targets.push(t);
                }
            }
            (found, targets)
        });
        self.commit_attr_scan(found, targets);
    }

    fn commit_attr_scan(&mut self, found: Vec<u32>, targets: Vec<u32>) {
        if !found.is_empty() {
            let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
            if held_from != u16::MAX {
                let mut active = false;
                for n in found {
                    if self.crate_of(n) >= held_from {
                        self.pm.as_mut().unwrap().held_attrs.push(n);
                    } else {
                        self.attr_pending.push(n);
                        active = true;
                    }
                }
                if active {
                    self.bump_item_epoch();
                }
            } else {
                self.attr_pending.extend(found);
                self.bump_item_epoch();
            }
        }
        if let Some(pm) = self.pm.as_mut() {
            for t in targets {
                if pm.body_targets.insert(t) {
                    self.body_pending.push(t);
                }
            }
        }
    }

    /// The attribute macros queued by the scan, in node order: each item's output replaces it. An item whose
    /// attribute names no macro yet (defined later) stays queued, and so does one an attribute proc macro will
    /// consume, unless this is the round's proc-macro turn (`pm_turn`: proc macros go last, `round_with`).
    pub(crate) fn expand_attrs(&mut self, outs: &mut Vec<Out>, st: &mut RoundStats, pm_turn: bool) {
        if self.attr_pending.is_empty() || (!pm_turn && self.attr_rule_names.is_empty()) {
            return;
        }
        let mut items = std::mem::take(&mut self.attr_pending);
        self.pm_invalidate_held_cache();
        items.sort_unstable();
        items.dedup();
        // The crates held back (`pm_hold_crates`: a program's, while its macro host's crates expand) wait.
        let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
        for item in items {
            let n = item as usize;
            if self.dead[n] != 0 || self.exp_of.contains_key(&item) {
                continue;
            }
            if held_from != u16::MAX && self.crate_of(item) >= held_from {
                self.attr_pending.push(item);
                continue;
            }
            let Some((attr, m, content)) = self.attr_macro_of(n).filter(|x| pm_turn || matches!(x.1, Custom::Rules(_)))
            else {
                self.attr_pending.push(item);
                continue;
            };
            // `#[derive(..)]` written before the attribute: rustc expands the derives first, on the item with the
            // attribute still on it; their output comes before the attribute's, in one expansion of the item.
            let derives = self.derives_before(n, attr);
            if !derives.is_empty() && !pm_turn && self.has_pm_derive(item) {
                self.attr_pending.push(item);
                continue;
            }
            if !derives.is_empty() {
                self.record_derive_helpers(item);
            }
            let stmts = self.stmt_position(n);
            let derived = (!derives.is_empty()).then(|| self.derive_first(item, &derives, outs, st)).flatten();
            let r = match m {
                Custom::Pm(m) => self.pm_attr(item, attr, m, content),
                Custom::Rules(m) => self.rules_attr(item, attr, m, content),
            };
            match r {
                Ok(mut o) => {
                    if let Some(d) = derived
                        && d.hi == o.lo
                    {
                        o.lo = d.lo;
                        o.derive_defers = d.derive_defers;
                    }
                    o.stmts = stmts;
                    outs.push(o);
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.diags.push(Diag { node: item, msg });
                    st.failed += 1;
                }
            }
        }
    }

    /// The `#[derive]` attributes of item `n` when all of them come before its attribute `attr` (none otherwise: a
    /// derive after the attribute is part of the attribute's input).
    pub(crate) fn derives_before(&self, n: usize, attr: u32) -> Vec<u32> {
        let (mut before, mut after) = (vec![], false);
        for c in self.arena.children(n) {
            if self.arena.kind(c) != k::ATTR {
                break;
            }
            if self.arena.flags(c) & 1 != 0 || self.dead[c] != 0 {
                continue;
            }
            let (mut any, mut all_derive) = (false, true);
            self.for_each_attr_effective(c, |x, y| {
                any = true;
                if self.derive_head(x, y).is_none() {
                    all_derive = false;
                }
            });
            if any && all_derive {
                if (c as u32) < attr {
                    before.push(c as u32);
                } else {
                    after = true;
                }
            }
        }
        if after { vec![] } else { before }
    }

    /// The derives `derives` of `item` before its attribute macro: their output (bodies not deferred: the attribute
    /// consumes the item they would be made from later), then the derive attributes are consumed (dead: neither the
    /// attribute's input nor a later derive pass sees them).
    fn derive_first(&mut self, item: u32, derives: &[u32], outs: &mut Vec<Out>, st: &mut RoundStats) -> Option<Out> {
        let defer = std::mem::replace(&mut self.opts.defer_bodies, false);
        let before = outs.len();
        self.custom_derives(&[item], outs, st);
        self.opts.defer_bodies = defer;
        for &d in derives {
            let end = self.arena.end(d as usize);
            self.dead[d as usize..end].fill(1);
        }
        (outs.len() > before).then(|| outs.pop()).flatten()
    }

    /// The attribute `attr` of `item` (content `lo..hi`) invoking the attribute rules `m` of a `macro_rules!`.
    fn rules_attr(&mut self, item: u32, attr: u32, m: u32, (lo, hi): (usize, usize)) -> Result<Out, String> {
        let n = item as usize;
        let (segs, _, path_end) = self.pm_attr_path(lo, hi);
        // `#[attr(args)]`: the arguments inside the delimiters; `#[attr]`: none.
        let args = if path_end < hi && kind::is_open(self.toks.kind[path_end]) {
            Some((path_end + 1, hi - 1))
        } else if path_end < hi {
            return Err("an attribute macro takes its arguments in a delimited group".into());
        } else {
            None
        };
        let pieces = self.pm_configured(n, false, attr);
        // The item is consumed: nothing inside it is expanded any more.
        let end = self.arena.end(n);
        self.dead[n + 1..end].fill(1);
        let path_tok = segs.first().map_or(lo as u32, |s| s.1);
        self.rules_custom(item, m, args, &pieces, path_tok)
    }

    /// Expands the attribute or derive rules `m` on the normalized input made of `args` and `pieces`: the output
    /// appended where the input was.
    fn rules_custom(
        &mut self,
        item: u32,
        m: u32,
        args: Option<(usize, usize)>,
        pieces: &[Piece],
        path_tok: u32,
    ) -> Result<Out, String> {
        let (in_lo, in_hi) = self.attr_input(args, pieces, path_tok);
        let call = Call { node: item, args: (in_lo, in_hi), path_tok };
        match self.expand_call(m, &call, None, false) {
            Ok(arm) => {
                let l = std::mem::take(&mut self.last);
                // The output takes the input's place (the input is not wanted any more: no body was deferred).
                self.toks.move_down(in_hi, in_lo);
                Ok(Out::new(in_lo as u32, self.toks.len() as u32, item, m, arm, l.ctx_base, (0, 0)))
            }
            Err(msg) => {
                self.truncate_toks(in_lo);
                Err(msg)
            }
        }
    }

    /// Appends the normalized input of an attribute or derive rule, `( args ) { pieces }`, and returns its token
    /// range. The delimiters are written at the place of `at` (the attribute's or the derive's path) in its context;
    /// only the matcher sees them.
    fn attr_input(&mut self, args: Option<(usize, usize)>, pieces: &[Piece], at: u32) -> (usize, usize) {
        let at = at as usize;
        let (plo, phi, ctx) = (self.toks.lo[at], self.toks.hi[at], self.toks.ctx[at]);
        let start = self.toks.len();
        let t = &mut self.toks;
        t.push(kind::OPEN_PAREN, 0, plo, phi, b'(' as u32, ctx);
        if let Some((a, b)) = args {
            t.copy_range(a, b);
        }
        t.push(kind::CLOSE_PAREN, 0, plo, phi, b')' as u32, ctx);
        t.push(kind::OPEN_BRACE, 0, plo, phi, b'{' as u32, ctx);
        for p in pieces {
            match *p {
                Piece::Run(a, b) => t.copy_range(a, b),
                Piece::Attr { pound, content: (a, b) } => {
                    // `#[content]`, at the `cfg_attr`'s `#`.
                    let (lo, hi, c) = (t.lo[pound], t.hi[pound], t.ctx[pound]);
                    t.push(kind::PUNCT, F_JOINT, lo, hi, b'#' as u32, c);
                    t.push(kind::OPEN_BRACKET, 0, lo, hi, b'[' as u32, c);
                    t.copy_range(a, b);
                    t.push(kind::CLOSE_BRACKET, 0, lo, hi, b']' as u32, c);
                }
            }
        }
        t.push(kind::CLOSE_BRACE, 0, plo, phi, b'}' as u32, ctx);
        (start, self.toks.len())
    }

    /// The custom derives of `item`: `(index in its derive list, macro, first token of the path)`.
    pub(crate) fn custom_derives_of(&self, item: usize) -> Vec<(u32, Custom, u32)> {
        self.custom_derives_of_with(item, None)
    }

    pub(crate) fn custom_derives_of_with(
        &self,
        item: usize,
        mut memo: Option<&mut super::scope::ResolveCtxMemo<'_>>,
    ) -> Vec<(u32, Custom, u32)> {
        if !self.any_derive_names() {
            return vec![];
        }
        let t = &self.toks;
        let a = &self.arena;
        let mut out = vec![];
        let mut k = 0u32;
        for c in a.children(item) {
            if a.kind(c) != k::ATTR {
                break;
            }
            if a.flags(c) & 1 != 0 {
                continue;
            }
            self.for_each_attr_effective(c, |lo, hi| {
                let Some(name) = self.derive_head(lo, hi) else { return };
                for (x, y) in split_commas(t, name + 2, hi - 1) {
                    if !(x..y).any(|i| t.kind[i] == kind::IDENT) {
                        continue;
                    }
                    let (segs, global, _) = self.pm_attr_path(x, y);
                    let custom = |m: u32| {
                        self.pm_decl_ref(m).is_some_and(|d| d.kind == DERIVE) || self.macros[m as usize].derive != NONE
                    };
                    if let Some(&(last, _)) = segs.last()
                        && (self.derive_name(last)
                            || memo
                                .as_deref()
                                .and_then(|m| m.is_use_alias(last))
                                .unwrap_or_else(|| self.is_use_alias(last)))
                        && let Some(m) = (match memo.as_deref_mut() {
                            Some(m) => self.resolve_path_memo(item as u32, &segs, global, m),
                            None => self.resolve_path(item as u32, &segs, global),
                        })
                        .and_then(|m| {
                            // (A bare name the crate imports: the import first, `resolve_imported`.)
                            if custom(m) || segs.len() > 1 || global {
                                Some(m)
                            } else {
                                let imp = match memo.as_deref_mut() {
                                    Some(mm) => self.resolve_imported_memo(item as u32, last, mm),
                                    None => self.resolve_imported(item as u32, last),
                                };
                                imp.filter(|&i| custom(i)).or(Some(m))
                            }
                        })
                    {
                        if self.pm_decl_ref(m).is_some_and(|d| d.kind == DERIVE) {
                            out.push((k, Custom::Pm(m), x as u32));
                        } else if self.macros[m as usize].derive != NONE {
                            out.push((k, Custom::Rules(self.macros[m as usize].derive), segs[0].1));
                        }
                    }
                    k += 1;
                }
            });
        }
        out
    }

    /// Whether one of `item`'s custom derives is a proc macro.
    pub(crate) fn has_pm_derive(&self, item: u32) -> bool {
        self.pm.is_some() && self.custom_derives_of(item as usize).iter().any(|d| matches!(d.1, Custom::Pm(_)))
    }

    /// Classifies the round's derive items in one pass (parallelized on the pool for large batches):
    /// `(builtin_only, rules_custom, pm_custom)`, preserving exact input order.
    pub(crate) fn classify_derives(&self, items: Vec<u32>) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        if !self.any_derive_names() || items.is_empty() {
            return (items, vec![], vec![]);
        }
        self.prescan_uses();
        let tags: Vec<u8> = self.with_renames_read(|ren| {
            let classify = |item: u32, memo: Option<&mut super::scope::ResolveCtxMemo<'_>>| -> u8 {
                let cs = self.custom_derives_of_with(item as usize, memo);
                if cs.is_empty() {
                    0
                } else if cs.iter().any(|d| matches!(d.1, Custom::Pm(_))) {
                    2
                } else {
                    1
                }
            };
            if items.len() >= 128 {
                self.par_map_blocks_with(
                    items.len(),
                    64,
                    items.len() / 16,
                    || super::scope::ResolveCtxMemo::with_renames(ren),
                    |memo, i| classify(items[i], Some(memo)),
                )
            } else {
                let mut memo = super::scope::ResolveCtxMemo::with_renames(ren);
                items.iter().map(|&it| classify(it, Some(&mut memo))).collect()
            }
        });
        let (mut builtin, mut rules, mut pm) = (vec![], vec![], vec![]);
        for (it, tag) in items.into_iter().zip(tags) {
            match tag {
                0 => builtin.push(it),
                1 => rules.push(it),
                _ => pm.push(it),
            }
        }
        (builtin, rules, pm)
    }

    /// The derives of `items` (each with a custom derive): the builtin derives' output (`derives_on_cpu`, which
    /// leaves the custom ones out), then each custom derive's output in list order, as one expansion of the item.
    pub(crate) fn custom_derives(&mut self, items: &[u32], outs: &mut Vec<Out>, st: &mut RoundStats) {
        for &item in items {
            let before = outs.len();
            let failed = self.derives_on_cpu(&[item], outs);
            let mut o = if outs.len() > before {
                outs.pop().unwrap()
            } else {
                let at = self.toks.len() as u32;
                Out::new(at, at, item, NONE, 0, 0, (0, 0))
            };
            debug_assert_eq!(o.hi as usize, self.toks.len());
            let mut ok = failed == 0;
            let pieces = self.pm_configured(item as usize, true, NONE);
            for (_, c, path_tok) in self.custom_derives_of(item as usize) {
                let r = match c {
                    Custom::Pm(m) => self.pm_derive(item, m, path_tok, &pieces),
                    Custom::Rules(m) => self.rules_custom(item, m, None, &pieces, path_tok).map(|_| ()),
                };
                match r {
                    Ok(()) => st.derives += 1,
                    Err(msg) => {
                        self.diags.push(Diag { node: item, msg });
                        ok = false;
                    }
                }
            }
            o.hi = self.toks.len() as u32;
            o.stmts = self.stmt_position(item as usize);
            if !ok {
                st.failed += 1;
            }
            outs.push(o);
        }
    }

    /// Collects `(val_lo, val_hi)` ranges of `<key> = <expr>` inside attribute content `lo..hi` where `<key>` is a
    /// semantic string attribute (`link_name`, `export_name`, `link_section`, `path`), recursing into `unsafe(...)`
    /// and true `cfg_attr(pred, ...)` wrappers.
    fn collect_attr_value_macros(&self, cr: usize, lo: usize, hi: usize, out: &mut Vec<(usize, usize)>) {
        let t = &self.toks;
        for (a, b) in split_commas(t, lo, hi) {
            let (a, b) = self.strip_invis_parens(a, b);
            if a >= b || t.kind[a] != kind::IDENT {
                continue;
            }
            let name = self.syms.text(&self.src, t.aux[a]);
            if name == b"unsafe" && a + 1 < b && kind::is_open(t.kind[a + 1]) {
                let end = group_end(&t.view(), a + 1, b);
                self.collect_attr_value_macros(cr, a + 2, end, out);
            } else if name == b"cfg_attr" && a + 1 < b && kind::is_open(t.kind[a + 1]) {
                let end = group_end(&t.view(), a + 1, b);
                let parts = split_commas(t, a + 2, end);
                if let Some(&(p0, p1)) = parts.first() {
                    let cx = crate::cfg::CfgCx { t, src: &self.src, syms: &self.syms };
                    if cx.eval(&self.crates[cr].cfg, p0, p1).unwrap_or(false) {
                        for &(sa, sb) in &parts[1..] {
                            self.collect_attr_value_macros(cr, sa, sb, out);
                        }
                    }
                }
            } else if matches!(name, b"link_name" | b"export_name" | b"link_section" | b"path")
                && a + 2 < b
                && t.kind[a + 1] == kind::PUNCT
                && t.aux[a + 1] == b'=' as u32
                && t.flags[a + 1] & F_JOINT == 0
            {
                out.push((a + 2, b));
            }
        }
    }

    /// Expands eager key-value macro calls inside semantic attributes (`link_name`, `export_name`, `link_section`,
    /// `path`, including inside `unsafe(...)` and `cfg_attr(...)`), rewriting each `k::ATTR` node's token span in place
    /// so downstream stages see the expanded string literal (e.g. `ring`'s `#[link_name = concat!(prefix!(), stringify!($name))]`).
    /// Returns `true` if at least one attribute value expanded.
    pub(crate) fn expand_attr_values(&mut self) -> bool {
        if self.attr_value_pending.is_empty() {
            return false;
        }
        let attrs = std::mem::take(&mut self.attr_value_pending);
        let mut still = Vec::new();
        let mut expanded_any = false;
        for attr in attrs {
            let ai = attr as usize;
            if self.dead[ai] != 0 {
                continue;
            }
            let cr = self.crate_of(attr) as usize;
            let (tlo, thi) = (self.arena.tok_lo[ai] as usize, (self.arena.tok_hi[ai] as usize).min(self.toks.len()));
            let (clo, chi) = self.attr_content(ai);
            let mut targets = Vec::new();
            self.collect_attr_value_macros(cr, clo, chi, &mut targets);
            if targets.is_empty() {
                continue;
            }
            let mut reps: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut any_unresolved = false;
            for (vlo, vhi) in targets {
                let (mut cur_lo, mut cur_hi) = (vlo, vhi);
                let mut any = false;
                for _ in 0..16 {
                    let (x, y) = self.strip_invis_parens(cur_lo, cur_hi);
                    let Some((segs, global, open)) = crate::builtins::lit::call_path(self, x, y) else { break };
                    let Some(m) = self.resolve_path(attr, &segs, global) else {
                        any_unresolved = true;
                        break;
                    };
                    let call = Call { node: attr, args: (open + 1, y - 1), path_tok: segs[0].1 };
                    let out_lo = self.toks.len();
                    let expanded = if self.pm_is(m) {
                        if self.pm.as_ref().is_some_and(|p| p.hold) {
                            Err(String::new())
                        } else {
                            self.pm_bang(attr, m, &call).map(|_| ())
                        }
                    } else {
                        self.expand_call(m, &call, None, false).map(|_| ())
                    };
                    if expanded.is_ok() {
                        cur_lo = out_lo;
                        cur_hi = self.toks.len();
                        any = true;
                    } else {
                        self.truncate_toks(out_lo);
                        any_unresolved = true;
                        break;
                    }
                }
                if any {
                    reps.push((vlo, vhi, cur_lo, cur_hi));
                }
            }
            if !reps.is_empty() {
                let new_lo = self.toks.len();
                let mut cur = tlo;
                for (vlo, vhi, rlo, rhi) in reps {
                    self.toks.copy_range(cur, vlo);
                    self.toks.copy_range(rlo, rhi);
                    cur = vhi;
                }
                self.toks.copy_range(cur, thi);
                self.arena.tok_lo[ai] = new_lo as u32;
                self.arena.tok_hi[ai] = self.toks.len() as u32;
                expanded_any = true;
            }
            if any_unresolved {
                still.push(attr);
            }
        }
        self.attr_value_pending = still;
        expanded_any
    }
}
