//! Invocations of proc macros: function-like calls (in item rounds and in bodies), attributes on items (the item is
//! replaced by the output: its expansion has the stub's macro id, and the splice emits the output in its place), and
//! derives (each derive's output follows the builtin derives' output of the item, one expansion per item). Which
//! items carry an attribute macro or a custom derive, and the rounds' order, are `driver/attrs.rs`'s (shared with the
//! attribute and derive rules of `macro_rules!`).

use super::input::Piece;
use super::services::Services;
use super::*;
use crate::arena::{NONE as NO_NODE, k};
use crate::builtins::Call;
use crate::driver::{Diag, Expander, Out, RoundStats, SyntaxError};
use crate::hygiene::{TRANSP_OPAQUE, TRANSP_SEMI};
use crate::tok::*;

/// Statements and expressions, which an attribute macro may stand on in a body (rustc: `proc_macro_hygiene`).
fn is_stmt(kd: u16) -> bool {
    (k::STMT_LET..=k::STMT_MACRO).contains(&kd)
}

fn is_expr(kd: u16) -> bool {
    (k::E_LIT..=k::E_USE).contains(&kd)
}

/// Expressions whose left operand an expression statement's attributes go to (rustc: `#[a] x + y` is `(#[a] x) + y`).
fn is_binary(kd: u16) -> bool {
    matches!(kd, k::E_BINARY | k::E_ASSIGN | k::E_ASSIGN_OP | k::E_CAST)
}

/// Incremental cache for [`Expander::pm_held_items`]: classifies each newly appended `attr_pending` item once and
/// only re-checks non-PM candidates when macro definitions or `use` renames change.
#[derive(Default)]
pub(crate) struct HeldCache {
    scanned_len: usize,
    first_item: u32,
    last_item: u32,
    confirmed_pm: Vec<u32>,
    other_attrs: Vec<u32>,
    checked_epoch: (usize, u64),
    no_rules_attrs: bool,
}

impl HeldCache {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.scanned_len = 0;
        self.confirmed_pm.clear();
        self.other_attrs.clear();
    }
}

/// Items held back by a pending proc-macro attribute (`Expander::pm_held_items`), paired with a `min..=max` range
/// guard and a 512-byte L1-resident bloom filter so 99% of ancestor steps in `contains_ancestor` avoid probing `FxSet`.
pub(crate) struct HeldItems {
    set: concorde_cpu::FxSet<u32>,
    min: u32,
    max: u32,
    bloom: [u64; 64],
}

impl Default for HeldItems {
    fn default() -> Self {
        Self { set: Default::default(), min: u32::MAX, max: 0, bloom: [0; 64] }
    }
}

impl HeldItems {
    #[inline]
    pub(crate) fn from_set(items: &concorde_cpu::FxSet<u32>) -> Self {
        let mut out = Self::default();
        for &n in items {
            out.insert(n);
        }
        out
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    #[inline]
    pub(crate) fn contains(&self, n: u32) -> bool {
        if self.set.is_empty() || n < self.min || n > self.max {
            return false;
        }
        let h = n.wrapping_mul(0x9E37_79B1);
        (self.bloom[((h >> 20) as usize) & 63] & (1u64 << (n & 63))) != 0 && self.set.contains(&n)
    }

    #[inline]
    fn insert(&mut self, n: u32) {
        if self.set.insert(n) {
            self.min = self.min.min(n);
            self.max = self.max.max(n);
            let h = n.wrapping_mul(0x9E37_79B1);
            self.bloom[((h >> 20) as usize) & 63] |= 1u64 << (n & 63);
        }
    }

    /// Whether `node` is in `self` or inside an ancestor in `self`.
    #[inline]
    pub(crate) fn contains_ancestor(&self, arena: &crate::arena::Arena, node: u32) -> bool {
        if self.set.is_empty() {
            return false;
        }
        let (min, max) = (self.min, self.max);
        let parent = &arena.parent;
        let lim = parent.len();
        let (mut n, mut steps) = (node, 0);
        while n != NO_NODE && steps <= lim {
            if n >= min && n <= max {
                let h = n.wrapping_mul(0x9E37_79B1);
                if (self.bloom[((h >> 20) as usize) & 63] & (1u64 << (n & 63))) != 0 && self.set.contains(&n) {
                    return true;
                }
            }
            n = parent[n as usize];
            steps += 1;
        }
        false
    }
}

impl Expander {
    /// Holds every proc-macro invocation back (`hold`) or lets them go to the host. The rounds expand proc macros only
    /// when nothing else is left to expand (`round_with`), so the order of the expansions, and the build's output, is
    /// the same whenever the host comes up: a program's front runs while its host is still being built, and holds the
    /// invocations until the bodies that cannot depend on them are done (`concorde-front` `run_with`).
    pub fn pm_hold(&mut self, hold: bool) {
        let parked = if let Some(pm) = self.pm.as_mut() {
            let changed = pm.hold != hold;
            pm.hold = hold;
            if !hold {
                let calls = std::mem::take(&mut pm.pm_call_pending);
                (changed || !calls.is_empty(), calls)
            } else {
                (changed, vec![])
            }
        } else {
            return;
        };
        if !parked.1.is_empty() {
            self.pending.extend(parked.1);
        }
        if parked.0 {
            self.bump_item_epoch();
        }
    }

    /// By expander crate id: whether the crate can see a proc macro's output (it is a stub crate or depends on one,
    /// directly or not). The other crates' bodies cannot depend on what the host makes.
    pub fn pm_dependent_crates(&self) -> Vec<bool> {
        let n = self.crates.len();
        let mut dep = vec![false; n];
        let Some(pm) = self.pm.as_ref() else { return dep };
        for &c in pm.crates.keys() {
            if let Some(d) = dep.get_mut(c as usize) {
                *d = true;
            }
        }
        // A fixpoint over the dependency edges: at most one round per crate.
        for _ in 0..n {
            let mut changed = false;
            for c in 0..n {
                if !dep[c] && self.crates[c].deps.iter().any(|d| dep.get(d.1 as usize).copied().unwrap_or(false)) {
                    dep[c] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        dep
    }

    /// Clears the incremental `pm_held_items` cache whenever `self.attr_pending` is drained or rewritten.
    #[inline]
    pub(crate) fn pm_invalidate_held_cache(&mut self) {
        if let Some(pm) = self.pm.as_mut() {
            pm.held_cache.clear();
        }
    }

    /// The items an attribute macro will consume (found by the scan, not expanded yet): nothing in them expands
    /// before it does, as in rustc, where the outer attribute goes first.
    pub(crate) fn pm_held_items(&mut self) -> HeldItems {
        if self.pm.is_none() {
            return HeldItems::default();
        }
        // The items waiting for an attribute proc macro (`attrs.rs`; a `macro_rules!` attribute's are expanded at the
        // start of every round) and the statements and expressions waiting for one.
        let mut out = HeldItems::default();
        if !self.attr_pending.is_empty() {
            let no_rules_attrs = self.attr_rule_names.is_empty();
            let ap_len = self.attr_pending.len();
            let first_item = self.attr_pending[0];
            // Check how much of `attr_pending` needs classification under the current `(macros, renames)` epoch.
            let mut cache = std::mem::take(&mut self.pm.as_mut().unwrap().held_cache);
            let valid_prefix = cache.scanned_len > 0
                && cache.scanned_len <= ap_len
                && cache.first_item == first_item
                && cache.last_item == self.attr_pending[cache.scanned_len - 1]
                && (no_rules_attrs || !cache.no_rules_attrs);
            if !valid_prefix {
                cache.clear();
            }
            let tail_len = ap_len - cache.scanned_len;
            if tail_len >= 64 || (cache.scanned_len > 0 && cache.other_attrs.len() >= 64) {
                self.prescan_uses();
            }
            let cur_epoch = self.with_renames_read(|ren| (self.macros.len(), ren.rev));
            let epoch_changed = cur_epoch != cache.checked_epoch;
            if !no_rules_attrs && epoch_changed && !cache.confirmed_pm.is_empty() {
                // A newly defined/imported `macro_rules!` attribute could shadow a previously confirmed PM attr.
                cache.clear();
            }
            let mut to_check: Vec<u32> = Vec::new();
            if epoch_changed && !cache.other_attrs.is_empty() {
                to_check.extend(
                    std::mem::take(&mut cache.other_attrs)
                        .into_iter()
                        .filter(|&i| self.dead[i as usize] == 0 && !self.exp_of.contains_key(&i)),
                );
            }
            if cache.scanned_len < ap_len {
                to_check.extend(
                    self.attr_pending[cache.scanned_len..]
                        .iter()
                        .copied()
                        .filter(|&i| self.dead[i as usize] == 0 && !self.exp_of.contains_key(&i)),
                );
            }
            if !to_check.is_empty() {
                if to_check.len() >= 64 {
                    self.prescan_uses();
                }
                let is_pm_attr = |i: u32, memo: &mut crate::driver::scope::ResolveCtxMemo<'_>| -> bool {
                    matches!(
                        self.attr_macro_of_with(i as usize, Some(memo)),
                        Some((_, crate::driver::attrs::Custom::Pm(_), _))
                    )
                };
                self.with_renames_read(|ren| {
                    if to_check.len() >= 64 {
                        let flags = self.par_map_blocks_with(
                            to_check.len(),
                            32,
                            to_check.len(),
                            || crate::driver::scope::ResolveCtxMemo::with_renames(ren),
                            |memo, idx| is_pm_attr(to_check[idx], memo),
                        );
                        for (i, keep) in to_check.into_iter().zip(flags) {
                            if keep {
                                cache.confirmed_pm.push(i);
                            } else {
                                cache.other_attrs.push(i);
                            }
                        }
                    } else {
                        let mut memo = crate::driver::scope::ResolveCtxMemo::with_renames(ren);
                        for i in to_check {
                            if is_pm_attr(i, &mut memo) {
                                cache.confirmed_pm.push(i);
                            } else {
                                cache.other_attrs.push(i);
                            }
                        }
                    }
                });
            }
            cache.scanned_len = ap_len;
            cache.first_item = first_item;
            cache.last_item = self.attr_pending[ap_len - 1];
            cache.checked_epoch = cur_epoch;
            cache.no_rules_attrs = no_rules_attrs;
            for &i in &cache.confirmed_pm {
                if self.dead[i as usize] == 0 && !self.exp_of.contains_key(&i) {
                    out.insert(i);
                }
            }
            self.pm.as_mut().unwrap().held_cache = cache;
        }
        if let Some(pm) = self.pm.as_ref() {
            for &i in &pm.body_targets {
                if self.dead[i as usize] == 0 && !self.exp_of.contains_key(&i) {
                    out.insert(i);
                }
            }
        }
        out
    }

    /// Borrows the proc-macro declaration behind stub macro `m` in O(1) without allocating or cloning.
    #[inline]
    pub(crate) fn pm_decl_ref(&self, m: u32) -> Option<&PmDecl> {
        let pm = self.pm.as_ref()?;
        let info = self.macros.get(m as usize)?;
        if info.crate_id < pm.stub_min || info.crate_id > pm.stub_max {
            return None;
        }
        let decls = pm.crates.get(&info.crate_id)?;
        if let Some(&idx) = pm.decl_idx.get(&(info.crate_id, info.name)) {
            return decls.get(idx);
        }
        let name = self.syms.text(&self.src, info.name);
        decls.iter().find(|d| d.name.as_bytes() == name)
    }

    /// The proc macro behind the stub macro `m`, if it is one.
    pub(crate) fn pm_decl(&self, m: u32) -> Option<PmDecl> {
        self.pm_decl_ref(m).cloned()
    }

    pub(crate) fn pm_is(&self, m: u32) -> bool {
        self.pm_decl_ref(m).is_some()
    }

    /// The hygiene contexts of one expansion of `m` called at token `call_tok` (`CTXS` of them: mixed site, def
    /// site) and the expansion's def-site, call-site and mixed-site spans.
    /// The call site's span runs from `call_tok` to `end_tok` (a call's closing delimiter), as rustc's covers the
    /// whole invocation.
    pub(super) fn pm_begin(&mut self, m: u32, call_tok: u32, end_tok: u32) -> [PmSpan; 3] {
        let call_ctx = self.toks.ctx[call_tok as usize];
        let (_, mixed) = self.hyg.begin(m, TRANSP_SEMI, &[call_ctx], call_tok, call_ctx);
        let (_, def) = self.hyg.begin(m, TRANSP_OPAQUE, &[0], call_tok, call_ctx);
        let mut s = self.pm_span(call_tok as usize);
        let e = self.pm_span(end_tok as usize);
        if e.file == s.file && e.hi > s.hi {
            s.hi = e.hi;
        }
        [PmSpan { ctx: def, ..s }, PmSpan { ctx: call_ctx, ..s }, PmSpan { ctx: mixed, ..s }]
    }

    /// Runs macro `d` on the host. Its warnings go to stderr; an error (a panic, an error diagnostic) fails the build
    /// (`syntax_errors`, which the front stops at) and the expansion.
    fn pm_run(
        &mut self,
        node: u32,
        d: &PmDecl,
        g: [PmSpan; 3],
        attr: Option<Vec<PmTok>>,
        input: Vec<PmTok>,
    ) -> Result<Vec<PmTok>, String> {
        let host = self.pm.as_ref().ok_or("no proc-macro host")?.host.clone();
        self.pm.as_mut().unwrap().invocations += 1;
        let out = {
            let mut h = host.lock().unwrap_or_else(|e| e.into_inner());
            let mut cx = Services::new(self, node);
            h.expand(d.index, g, attr.as_deref(), &input, &mut cx)
        };
        self.pm_received(node, d, out)
    }

    /// Runs a batch of proc-macro jobs on the host and counts their invocations.
    pub(super) fn pm_expand_many(&mut self, jobs: &[PmJob]) -> Vec<Result<PmOut, String>> {
        let host = self.pm.as_ref().expect("proc macros set up").host.clone();
        self.pm.as_mut().unwrap().invocations += jobs.len();
        let mut h = host.lock().unwrap_or_else(|e| e.into_inner());
        let mut cx = Services::new(self, NO_NODE);
        h.expand_many(jobs, &mut cx)
    }

    /// The token stream of an attribute's arguments (`#[attr(args)]` -> `args`; `#[attr]` -> empty).
    pub(super) fn pm_attr_args(&self, lo: usize, hi: usize) -> Vec<PmTok> {
        let (_, _, path_end) = self.pm_attr_path(lo, hi);
        if path_end < hi && kind::is_open(self.toks.kind[path_end]) {
            self.pm_tokens(&[Piece::Run(path_end + 1, hi - 1)])
        } else {
            Vec::new()
        }
    }

    /// Marks a body attribute target and its sibling attribute dead and removes it from `pm.body_targets`.
    fn pm_kill_body_attr(&mut self, node: u32, attr: u32) {
        let end = self.arena.end(node as usize);
        self.dead[node as usize + 1..end].fill(1);
        let attr_end = self.arena.end(attr as usize);
        if !(node as usize..end).contains(&(attr as usize)) {
            self.dead[attr as usize..attr_end].fill(1);
        }
        if let Some(pm) = self.pm.as_mut() {
            pm.body_targets.remove(&node);
        }
    }

    /// Validates a host output by reference (reporting warnings/errors/panics identically to [`Self::pm_received`])
    /// without moving or dropping `PmOut::tokens` on the main thread when a pre-staged `StagedPmOut` is already ready.
    pub(super) fn pm_received_ref(
        &mut self,
        node: u32,
        d: &PmDecl,
        out: &Result<PmOut, String>,
    ) -> Result<(), String> {
        let fail = |ex: &mut Expander, msg: String| {
            let token = ex.arena.tok_lo.get(node as usize).copied().unwrap_or(0);
            ex.syntax_errors.push(SyntaxError { token, call: NO_NODE, message: format!("error: {msg}") });
            msg
        };
        let out = match out {
            Ok(o) => o,
            Err(e) => return Err(fail(self, e.clone())),
        };
        let mut err = None;
        for (level, msg, spans) in &out.diags {
            let at = spans.first().map_or(String::new(), |s| self.pm_where(*s));
            match level {
                0 => err = err.or(Some(format!("{msg}{at}"))),
                1 => eprintln!("warning: {msg}{at}"),
                2 => eprintln!("note: {msg}{at}"),
                _ => eprintln!("help: {msg}{at}"),
            }
        }
        match &out.tokens {
            Ok(_) if err.is_some() => Err(fail(self, err.unwrap())),
            Ok(_) => Ok(()),
            Err(p) => {
                let what = match d.kind {
                    BANG => "proc macro",
                    DERIVE => "proc-macro derive",
                    _ => "custom attribute",
                };
                let msg = match p {
                    Some(m) => format!("{what} panicked\n  = help: message: {m}"),
                    None => format!("{what} panicked"),
                };
                Err(fail(self, msg))
            }
        }
    }

    /// What the host made of an invocation of `d` at `node`: the output tokens, or the error (reported as `pm_run`
    /// says).
    pub(super) fn pm_received(
        &mut self,
        node: u32,
        d: &PmDecl,
        out: Result<PmOut, String>,
    ) -> Result<Vec<PmTok>, String> {
        self.pm_received_ref(node, d, &out)?;
        match out {
            Ok(PmOut { tokens: Ok(t), .. }) => Ok(t),
            _ => unreachable!("pm_received_ref returned Ok"),
        }
    }

    /// ` (file:line:col)` of a span, for messages.
    fn pm_where(&mut self, s: PmSpan) -> String {
        if s.file == NO_FILE {
            return String::new();
        }
        let i = Services::new(self, NO_NODE).span_info(s);
        format!(" (at {}:{}:{})", i.file, i.line, i.col)
    }

    /// A function-like call of `m` at `node` (`call` its arguments): the output appended at the end of the token
    /// buffer, its range returned.
    pub(crate) fn pm_bang(&mut self, node: u32, m: u32, call: &Call) -> Result<(usize, usize), String> {
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        let g = self.pm_begin(m, call.path_tok, call.args.1 as u32);
        if d.kind != BANG {
            return Err(format!("`{}` is not a function-like proc macro", d.name));
        }
        let input = self.pm_tokens(&[super::input::Piece::Run(call.args.0, call.args.1)]);
        let out = self.pm_run(node, &d, g, None, input)?;
        self.pm_append(&out, self.crate_of(node))
    }

    /// The function-like proc-macro calls of an item round, in node order.
    pub(crate) fn pm_calls(&mut self, calls: &[(u32, u32, Call)], outs: &mut Vec<Out>, st: &mut RoundStats) {
        for &(node, m, ref call) in calls {
            match self.pm_bang(node, m, call) {
                Ok((lo, hi)) => {
                    let args = (call.args.0 as u32, call.args.1 as u32);
                    outs.push(Out::new(lo as u32, hi as u32, node, m, 0, 0, args));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.diags.push(Diag { node, msg });
                    st.failed += 1;
                }
            }
        }
    }

    /// The path of an attribute's content `lo..hi` (`a::b` before its arguments): `(segments, global, end)`.
    pub(crate) fn pm_attr_path(&self, lo: usize, hi: usize) -> (crate::driver::chain::CallSegs, bool, usize) {
        use crate::driver::chain::CallSegs;
        let t = &self.toks;
        let mut stack = [(0u32, 0u32); 4];
        let mut len = 0usize;
        let mut heap: Option<Vec<(u32, u32)>> = None;
        let mut i = lo;
        let global = i + 1 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32;
        if global {
            i += 2;
        }
        while i < hi && t.kind[i] == kind::IDENT {
            let seg = (t.aux[i], i as u32);
            if let Some(v) = heap.as_mut() {
                v.push(seg);
            } else if len < stack.len() {
                stack[len] = seg;
                len += 1;
            } else {
                let mut v = Vec::with_capacity(8);
                v.extend_from_slice(&stack);
                v.push(seg);
                heap = Some(v);
            }
            i += 1;
            if i + 2 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.kind[i + 1] == kind::PUNCT {
                i += 2;
            } else {
                break;
            }
        }
        let segs = match heap {
            Some(v) => CallSegs::Heap(v),
            None => CallSegs::Inline(stack, len as u8),
        };
        (segs, global, i)
    }

    /// The attribute `attr` of `item` (content `lo..hi`) invoking the attribute proc macro `m`: the output appended,
    /// an `Out` with the stub's macro id (the splice emits the output in the item's place).
    pub(crate) fn pm_attr(&mut self, item: u32, attr: u32, m: u32, (lo, hi): (usize, usize)) -> Result<Out, String> {
        let n = item as usize;
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        let g = self.pm_begin(m, lo as u32, hi as u32);
        let attr_toks = self.pm_attr_args(lo, hi);
        let pieces = self.pm_configured(n, false, attr);
        let input = self.pm_tokens(&pieces);
        // The item is consumed: nothing inside it is expanded any more.
        let end = self.arena.end(n);
        self.dead[n + 1..end].fill(1);
        let (lo, hi) =
            self.pm_run(item, &d, g, Some(attr_toks), input).and_then(|o| self.pm_append(&o, self.crate_of(item)))?;
        Ok(Out::new(lo as u32, hi as u32, item, m, 0, g[2].ctx, (0, 0)))
    }

    /// The derive proc macro `m` (its path at `path_tok`) on `item`, whose configured tokens are `pieces`: the output
    /// appended.
    pub(crate) fn pm_derive(&mut self, item: u32, m: u32, path_tok: u32, pieces: &[Piece]) -> Result<(), String> {
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        let g = self.pm_begin(m, path_tok, path_tok);
        let input = self.pm_tokens(pieces);
        self.pm_run(item, &d, g, None, input).and_then(|t| self.pm_append(&t, self.crate_of(item))).map(|_| ())
    }

    /// What the attribute node `attr` stands on in a body: the `let` or macro statement it is a leading attribute of,
    /// the leftmost operand of the expression statement it is one of (rustc gives an expression statement's
    /// attributes to it: `#[a] x + y` is `(#[a] x) + y`), or the expression after it and the attributes beside it (the
    /// parser makes an expression's attributes its siblings).
    pub(crate) fn pm_attr_target(&self, attr: usize) -> Option<u32> {
        let a = &self.arena;
        let p = a.parent[attr];
        if p == NO_NODE {
            return None;
        }
        let (p, pk) = (p as usize, a.kind(p as usize));
        if crate::driver::attrs::is_item_kind(pk)
            || matches!(pk, k::FIELD | k::VARIANT | k::LIFETIME_PARAM | k::TYPE_PARAM | k::CONST_PARAM)
        {
            return None;
        }
        if is_stmt(pk) && a.children(p).take_while(|&c| a.kind(c) == k::ATTR).any(|c| c == attr) {
            return Some(self.pm_stmt_target(p) as u32);
        }
        // The next sibling after this attribute and any that follow it.
        let mut n = a.end(attr);
        while n < a.len() && a.parent[n] == p as u32 && a.kind(n) == k::ATTR {
            n = a.end(n).max(n + 1);
        }
        (n < a.len() && a.parent[n] == p as u32 && is_expr(a.kind(n))).then_some(n as u32)
    }

    /// What the leading attributes of statement `s` stand on: the statement, unless it is an expression statement of
    /// a binary operator, an assignment or a cast, whose leftmost operand they go to.
    fn pm_stmt_target(&self, s: usize) -> usize {
        let a = &self.arena;
        if !matches!(a.kind(s), k::STMT_EXPR | k::STMT_SEMI) {
            return s;
        }
        match a.children(s).find(|&c| a.kind(c) != k::ATTR) {
            Some(e) if is_binary(a.kind(e)) => self.pm_operand(e),
            _ => s,
        }
    }

    /// The leftmost operand of expression `e`: down the left operands of binary operators, assignments and casts.
    fn pm_operand(&self, mut e: usize) -> usize {
        let a = &self.arena;
        // Each step goes one level down: bounded by the arena.
        for _ in 0..a.len() {
            if !is_binary(a.kind(e)) {
                break;
            }
            match a.children(e).find(|&c| a.kind(c) != k::ATTR) {
                Some(c) if is_expr(a.kind(c)) => e = c,
                _ => break,
            }
        }
        e
    }

    /// The attribute macro body node `n` (a statement or an expression) carries: `(attribute node, macro, content
    /// range, parse entry of the output)`. A `let` or macro statement's are its leading attributes; an expression's the
    /// attributes right before it, or, when it is the leftmost operand of an expression statement, the statement's.
    pub(crate) fn pm_body_attr(&self, n: usize) -> Option<(u32, u32, (usize, usize), u32)> {
        let pm = self.pm.as_ref()?;
        if pm.attr_names.is_empty() || self.dead[n] != 0 {
            return None;
        }
        let a = &self.arena;
        let kd = a.kind(n);
        let leading = |s: usize| -> Vec<usize> { a.children(s).take_while(|&c| a.kind(c) == k::ATTR).collect() };
        let (attrs, entry): (Vec<usize>, u32) = if is_stmt(kd) {
            if self.pm_stmt_target(n) != n {
                return None;
            }
            (leading(n), crate::parse::ENTRY_STMTS)
        } else if is_expr(kd) {
            let p = a.parent[n];
            if p == NO_NODE {
                return None;
            }
            let kids: Vec<usize> = a.children(p as usize).collect();
            let at = kids.iter().position(|&c| c == n)?;
            let mut lo = at;
            while lo > 0 && a.kind(kids[lo - 1]) == k::ATTR {
                lo -= 1;
            }
            if lo < at && !(lo == 0 && is_stmt(a.kind(p as usize))) {
                (kids[lo..at].to_vec(), crate::parse::ENTRY_EXPR)
            } else {
                // The leftmost operand of an expression statement: the statement's attributes.
                let mut c = n;
                let stmt = loop {
                    let p = a.parent[c];
                    if p == NO_NODE {
                        return None;
                    }
                    let (p, pk) = (p as usize, a.kind(p as usize));
                    let first = a.children(p).find(|&x| a.kind(x) != k::ATTR);
                    if first != Some(c) {
                        return None;
                    }
                    if matches!(pk, k::STMT_EXPR | k::STMT_SEMI) && c != n {
                        break p;
                    }
                    if !is_binary(pk) {
                        return None;
                    }
                    c = p;
                };
                (leading(stmt), crate::parse::ENTRY_EXPR)
            }
        } else {
            return None;
        };
        for c in attrs {
            if a.flags(c) & 1 != 0 || self.dead[c] != 0 {
                continue;
            }
            for (lo, hi) in self.attr_effective(c) {
                let (segs, global, _) = self.pm_attr_path(lo, hi);
                let Some(&(last, _)) = segs.last() else { continue };
                if !pm.attr_names.contains(&last) && !self.is_use_alias(last) {
                    continue;
                }
                if let Some(m) = self.resolve_path(n as u32, &segs, global)
                    && self.pm_decl_ref(m).is_some_and(|d| d.kind == ATTR)
                {
                    return Some((c as u32, m, (lo, hi), entry));
                }
            }
        }
        None
    }

    /// Runs the attribute macro `m` (attribute node `attr`, content `lo..hi`) on the body statement or expression
    /// `node`, which it consumes (and the attribute with it): its output appended at the end of the token buffer.
    pub(crate) fn pm_body_attr_run(
        &mut self,
        node: u32,
        m: u32,
        attr: u32,
        (lo, hi): (usize, usize),
    ) -> Result<(), String> {
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        if d.kind != ATTR {
            return Err(format!("`{}` is not an attribute macro", d.name));
        }
        let g = self.pm_begin(m, lo as u32, hi as u32);
        let attr_toks = self.pm_attr_args(lo, hi);
        let input = self.pm_tokens(&self.pm_configured(node as usize, false, attr));
        self.pm_kill_body_attr(node, attr);
        let out = self.pm_run(node, &d, g, Some(attr_toks), input)?;
        self.pm_append(&out, self.crate_of(node)).map(|_| ())
    }

    /// Runs all eligible body proc-macro calls (`pm_bang` and `pm_body_attr`) of a body round in one parallel
    /// `PmHost::expand_many` batch across all host processes, staging output tokens in parallel when large.
    pub(crate) fn pm_run_body_batch(
        &mut self,
        batch: &[(u32, u32, Call, u32)],
    ) -> Vec<Option<(PmDecl, Result<PmOut, String>, Option<Result<output::StagedPmOut, String>>)>> {
        let mut results: Vec<Option<(PmDecl, Result<PmOut, String>, Option<Result<output::StagedPmOut, String>>)>> =
            (0..batch.len()).map(|_| None).collect();
        if batch.len() < 2 || self.pm.is_none() {
            return results;
        }
        type PrepItem = (u32, u32, PmDecl, u32, u32, Option<Vec<PmTok>>, Vec<PmTok>);
        let this: &Expander = &*self;
        let prep_one = |&(node, m, call, attr): &(u32, u32, Call, u32)| -> Option<PrepItem> {
            let d = this.pm_decl(m)?;
            let (call_tok, end_tok, attr_toks, input) = if attr == NO_NODE {
                if d.kind != BANG {
                    return None;
                }
                let input = this.pm_tokens(&[Piece::Run(call.args.0, call.args.1)]);
                (call.path_tok, call.args.1 as u32, None, input)
            } else {
                if d.kind != ATTR {
                    return None;
                }
                let (lo, hi) = call.args;
                let attr_toks = this.pm_attr_args(lo, hi);
                let input = this.pm_tokens(&this.pm_configured(node as usize, false, attr));
                (lo as u32, hi as u32, Some(attr_toks), input)
            };
            Some((node, m, d, call_tok, end_tok, attr_toks, input))
        };
        let prepped: Vec<Option<PrepItem>> = if batch.len() >= 16 {
            self.par_map_blocks(batch.len(), 8, batch.len() * 4, |idx| prep_one(&batch[idx]))
        } else {
            batch.iter().map(prep_one).collect()
        };
        let mut idx_map: Vec<usize> = Vec::with_capacity(batch.len());
        let mut decls: Vec<PmDecl> = Vec::with_capacity(batch.len());
        let mut jobs: Vec<PmJob> = Vec::with_capacity(batch.len());
        for (i, item) in prepped.into_iter().enumerate() {
            if let Some((node, m, d, call_tok, end_tok, attr_toks, input)) = item {
                let globals = self.pm_begin(m, call_tok, end_tok);
                let index = d.index;
                idx_map.push(i);
                decls.push(d);
                jobs.push(PmJob { index, globals, attr: attr_toks, input, node });
            }
        }
        if jobs.is_empty() {
            return results;
        }
        let mut raw = self.pm_expand_many(&jobs);
        let n_jobs = jobs.len();
        let jobs_toks: usize = jobs.iter().map(|j| j.input.len() + j.attr.as_ref().map_or(0, Vec::len)).sum();
        let job_nodes: Vec<u32> = jobs.iter().map(|j| j.node).collect();
        self.drop_pm_jobs_bg(jobs, jobs_toks);
        if raw.len() != n_jobs {
            raw = (0..n_jobs).map(|_| Err("proc-macro host: outputs missing".into())).collect();
        }
        let mut opt_raw: Vec<Option<Result<PmOut, String>>> = raw.into_iter().map(Some).collect();
        let mut staged = self.pm_stage_outputs(&job_nodes, &mut opt_raw);
        for (j, ((orig_i, decl), out)) in idx_map.into_iter().zip(decls).zip(opt_raw).enumerate() {
            let st = staged.get_mut(j).and_then(Option::take);
            results[orig_i] = Some((decl, out.unwrap(), st));
        }
        results
    }

    /// Commits one pre-executed body proc-macro call's side effects (`dead` marks, diagnostics, symbols, `src.ext`,
    /// `ext_pos`) in exact serial call order without touching `self.toks`, returning either a staged token buffer for
    /// deferred parallel flush or raw `PmTok`s when un-staged.
    pub(crate) fn pm_prepare_body_batched(
        &mut self,
        node: u32,
        attr: u32,
        decl: &PmDecl,
        out: Result<PmOut, String>,
        staged: Option<Result<output::StagedPmOut, String>>,
    ) -> Result<PreparedBodyPm, String> {
        if attr != NO_NODE {
            self.pm_kill_body_attr(node, attr);
        }
        if let Some(res) = staged {
            self.pm_received_ref(node, decl, &out)?;
            let st = res?;
            let (toks, local_base, shift, has_local) = self.pm_prepare_staged(st);
            return Ok(PreparedBodyPm::Staged(toks, local_base, shift, has_local));
        }
        let toks = self.pm_received(node, decl, out)?;
        Ok(PreparedBodyPm::Raw(toks))
    }
}

/// Output of [`Expander::pm_prepare_body_batched`]: either a pre-staged `Toks` slice ready for deferred parallel copy
/// in `flush_with`, or raw `PmTok`s when below the parallel staging threshold (or empty).
pub(crate) enum PreparedBodyPm {
    Staged(crate::tok::Toks, u32, u32, bool),
    Raw(Vec<PmTok>),
}

#[cfg(test)]
mod tests {
    use super::{HeldCache, HeldItems};
    use crate::arena::{Arena, NONE};

    #[test]
    fn held_items_bloom_and_from_set_match_exact_ancestors() {
        let mut arena = Arena::default();
        // Build a 10-node tree: 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5 -> 6, 4 -> 7, 0 -> 8 -> 9.
        let parents = [NONE, 0, 1, 2, 0, 4, 5, 4, 0, 8];
        for p in parents {
            arena.head.push(0);
            arena.parent.push(p);
            arena.size.push(1);
            arena.tok_lo.push(0);
            arena.tok_hi.push(0);
            arena.payload.push(0);
        }
        let mut set = concorde_cpu::FxSet::default();
        set.insert(2);
        set.insert(4);
        let held = HeldItems::from_set(&set);
        assert!(!held.is_empty());
        assert!(held.contains(2));
        assert!(held.contains(4));
        assert!(!held.contains(0));
        assert!(!held.contains(3));
        assert!(!held.contains(9));
        for node in 0..parents.len() as u32 {
            let expected = matches!(node, 2 | 3 | 4 | 5 | 6 | 7);
            assert_eq!(held.contains_ancestor(&arena, node), expected, "node {node}");
        }
        let empty = HeldItems::default();
        assert!(empty.is_empty());
        assert!(!empty.contains(2));
        assert!(!empty.contains_ancestor(&arena, 3));

        let mut hc = HeldCache { scanned_len: 5, confirmed_pm: vec![1, 2], other_attrs: vec![3], ..Default::default() };
        hc.clear();
        assert_eq!(hc.scanned_len, 0);
        assert!(hc.confirmed_pm.is_empty());
        assert!(hc.other_attrs.is_empty());
    }
}
