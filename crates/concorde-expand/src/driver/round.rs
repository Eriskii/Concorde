//! Rounds: expand every ready invocation, parse the outputs, merge them, scan what they contain.

use super::*;
use crate::builtins::{self, Call};
use crate::expand::{ExpandError, expand_rules_full_with};
use crate::parse::FragParser;
use crate::program::MF_OPAQUE;
use concorde_cpu::trace;

#[derive(Clone, Debug, Default)]
pub struct RoundStats {
    pub round: usize,
    pub invocations: usize,
    pub derives: usize,
    pub unresolved: usize,
    pub failed: usize,
    /// Invocations the backend handed back to the CPU.
    pub fallbacks: usize,
    pub tokens: usize,
    pub nodes: usize,
    pub parse_errors: usize,
    pub expand_ms: f64,
    /// Of `expand_ms`: the `macro_rules!` invocations (backend or CPU interpreters), the builtins, the derives.
    pub rules_ms: f64,
    pub builtin_ms: f64,
    pub derive_ms: f64,
    pub parse_ms: f64,
    pub scan_ms: f64,
}

/// Parsed nodes from which a round's parse is dropped on a thread of its own.
pub(super) const DROP_BESIDE_NODES: usize = 1 << 17;

impl Expander {
    /// Applies cfg to and scans the crate roots, queuing everything expansion starts from.
    pub fn start(&mut self) {
        let roots: Vec<(usize, usize)> =
            self.crates.iter().map(|c| (c.root as usize, self.arena.end(c.root as usize))).collect();
        self.kill_scan(roots);
    }

    /// Expansions still waiting (no macro resolved yet for them).
    pub fn pending_calls(&self) -> usize {
        let pm = self.pm.as_ref().map_or(0, |p| {
            p.held_calls.len() + p.held_derives.len() + p.pm_call_pending.len() + p.pm_derive_pending.len()
        });
        self.pending.len() + self.derive_pending.len() + pm
    }

    /// `resolve_call` of the nodes of `calls` that `take` takes (`None` for the others), on the pool for many.
    fn resolve_calls(&self, calls: &[u32], take: &(dyn Fn(u32) -> bool + Sync)) -> Vec<Option<u32>> {
        self.with_renames_read(|ren| {
            self.par_map_blocks_with(
                calls.len(),
                64,
                calls.len() / 16,
                || super::scope::ResolveCtxMemo::with_renames(ren),
                |memo, i| {
                    let node = calls[i];
                    take(node).then(|| self.resolve_call_memo(node, memo)).flatten()
                },
            )
        })
    }

    /// Expands one invocation on the CPU, appending its output tokens. With `ctx_base` the hygiene contexts were
    /// already allocated (a batch backend did it). Returns the arm (0 for builtins).
    pub(crate) fn expand_call(
        &mut self,
        m: u32,
        call: &Call,
        ctx_base: Option<u32>,
        defer: bool,
    ) -> Result<u32, String> {
        self.last = LastExpand::default();
        let info = &self.macros[m as usize];
        if info.builtin != 0 {
            let id = info.builtin;
            builtins::expand_builtin(self, m, id, call)?;
            return Ok(0);
        }
        let ctx_base = ctx_base.unwrap_or_else(|| self.begin_rules(m, call));
        self.last.ctx_base = ctx_base;
        let args = (call.args.0 as u32, call.args.1 as u32);
        self.last.args = args;
        let transparent = self.prog.macros[m as usize][2] & crate::program::MF_TRANSPARENT != 0;
        let defer = defer && self.opts.defer_bodies && !transparent;
        let caps = crate::expand::ExpandCaps::default();
        let r = match expand_rules_full_with(
            &self.prog,
            m,
            &mut self.toks,
            &self.src,
            call.args,
            ctx_base,
            &mut self.scr,
            caps,
            None,
            defer,
        ) {
            Err(ExpandError::Plan(crate::isa::PS_NEEDS_HOST)) => {
                // `${concat(..)}` or a count the GPU cannot do: new identifiers are interned afterwards, in the
                // order the transcriber asked for them, so the provisional ids it was given are the real ones.
                self.syms.prepare(&self.src);
                let base = self.syms.len() as u32;
                let mut pending: Vec<Vec<u8>> = vec![];
                let (syms, src) = (&self.syms, &self.src);
                let mut intern = |text: &[u8]| -> u32 {
                    if let Some(id) = syms.peek(src, text) {
                        return id;
                    }
                    match pending.iter().position(|p| p == text) {
                        Some(k) => base + k as u32,
                        None => {
                            pending.push(text.to_vec());
                            base + pending.len() as u32 - 1
                        }
                    }
                };
                let r = crate::expand::expand_rules_full_with(
                    &self.prog,
                    m,
                    &mut self.toks,
                    &self.src,
                    call.args,
                    ctx_base,
                    &mut self.scr,
                    Default::default(),
                    Some(&mut intern),
                    defer,
                );
                for text in pending {
                    let id = self.syms.intern(&mut self.src, &text);
                    debug_assert!(id >= base);
                }
                r
            }
            r => r,
        };
        // No arm matches with the doc comments skipped: match again with them written as `#[doc = ".."]` attributes.
        let r = match r {
            Err(ExpandError::NoMatch(s)) => match self.desugar_docs(call.args.0, call.args.1) {
                Some(args) => {
                    let out = self.toks.len();
                    let caps = crate::expand::ExpandCaps::default();
                    let prog = &self.prog;
                    let r2 = expand_rules_full_with(
                        prog,
                        m,
                        &mut self.toks,
                        &self.src,
                        args,
                        ctx_base,
                        &mut self.scr,
                        caps,
                        None,
                        false,
                    );
                    match r2 {
                        Ok(e) => {
                            // The output follows the call directly (it copied what it took from the attributes).
                            self.toks.move_down(out, args.0);
                            Ok(crate::expand::Expansion { lo: args.0, hi: self.toks.len(), ..e })
                        }
                        Err(_) => {
                            self.toks.move_down(self.toks.len(), args.0);
                            Err(ExpandError::NoMatch(s))
                        }
                    }
                }
                None => Err(ExpandError::NoMatch(s)),
            },
            r => r,
        };
        match r {
            Ok(e) => {
                if transparent {
                    let call_ctx = self.toks.ctx[call.path_tok as usize];
                    for i in e.lo..e.hi {
                        if self.toks.ctx[i] >= ctx_base && self.toks.aux[i] != DOLLAR_CRATE {
                            self.toks.ctx[i] = call_ctx;
                        }
                    }
                }
                self.last.defers = e.defers;
                self.last.stack = e.stack;
                Ok(e.arm)
            }
            Err(ExpandError::NoMatch(s)) => {
                Err(format!("no rules expected this token in macro call (arm statuses {s:?})"))
            }
            Err(e) => Err(format!("{e:?}")),
        }
    }

    /// Whether tokens `lo..hi` hold a doc comment (NEON 64B/16B scan on AArch64).
    #[inline]
    pub(super) fn has_docs(&self, lo: usize, hi: usize) -> bool {
        contains_u8_fast(&self.toks.kind[lo..hi], kind::DOC)
    }

    /// rustc's matcher sees a doc comment in the input of a `macro_rules!` or `macro` macro as the attribute it stands
    /// for (`desugar_doc_comments`), and transcribes it so: when `m` is such a macro and the arguments of `call` hold
    /// doc comments, `call` takes a copy of them with each written as `#[doc = r".."]` (`desugar_docs`). Serial (it
    /// appends tokens and source text): the callers do it before the outputs of their round. Builtins and proc
    /// macros keep the doc comments.
    pub(super) fn docs_as_attrs(&mut self, m: u32, call: &mut Call) {
        if self.macros[m as usize].builtin != 0 || self.pm_is(m) {
            return;
        }
        if let Some(args) = self.desugar_docs(call.args.0, call.args.1) {
            call.args = args;
        }
    }

    /// The tokens `lo..hi` with each doc comment written as the attribute it stands for (`/// x` as `#[doc = r" x"]`,
    /// `//! x` as `#![doc = r" x"]`, the raw string with as many `#` as its text needs), appended to the token buffer;
    /// `None` when there is no doc comment. rustc's macro matcher sees doc comments so (`desugar_doc_comments`); the
    /// matcher here skips them, which matches the same everywhere but where an arm needs the attribute
    /// (`($x:expr, #[$y:meta])`): `expand_call` matches again on this copy when no arm matched.
    fn desugar_docs(&mut self, lo: usize, hi: usize) -> Option<(usize, usize)> {
        let Some(first) = self.toks.kind[lo..hi].iter().position(|&k| k == kind::DOC) else {
            return None;
        };
        let start = self.toks.len();
        let mut lit: Vec<u8> = Vec::with_capacity(128);
        let mut run_lo = lo;
        let mut i = lo + first;
        while i < hi {
            if self.toks.kind[i] != kind::DOC {
                i += 1;
                continue;
            }
            if run_lo < i {
                self.toks.copy_range(run_lo, i);
            }
            let (tlo, thi, ctx) = (self.toks.lo[i], self.toks.hi[i], self.toks.ctx[i]);
            let inner = {
                let (inner, data, hashes) = crate::print::doc_comment_parts(self.src.text(tlo, thi));
                lit.clear();
                lit.reserve(data.len() + 2 * hashes + 3);
                lit.push(b'r');
                lit.resize(lit.len() + hashes, b'#');
                lit.push(b'"');
                lit.extend_from_slice(data);
                lit.push(b'"');
                lit.resize(lit.len() + hashes, b'#');
                inner
            };
            let (llo, lhi) = self.src.add(&lit);
            let t = &mut self.toks;
            t.push(kind::PUNCT, if inner { F_JOINT } else { 0 }, tlo, thi, b'#' as u32, ctx);
            if inner {
                t.push(kind::PUNCT, 0, tlo, thi, b'!' as u32, ctx);
            }
            t.push(kind::OPEN_BRACKET, 0, tlo, thi, b'[' as u32, ctx);
            t.push(kind::IDENT, 0, tlo, thi, concorde_lex::sym::S_DOC, ctx);
            t.push(kind::PUNCT, 0, tlo, thi, b'=' as u32, ctx);
            t.push(kind::LIT_RAW_STR, 0, llo, lhi, NO_SYM, ctx);
            t.push(kind::CLOSE_BRACKET, 0, tlo, thi, b']' as u32, ctx);
            i += 1;
            run_lo = i;
        }
        if run_lo < hi {
            self.toks.copy_range(run_lo, hi);
        }
        Some((start, self.toks.len()))
    }

    /// Allocates the hygiene contexts of an expansion of the `macro_rules!`/`macro` macro `m`.
    pub(super) fn begin_rules(&mut self, m: u32, call: &Call) -> u32 {
        let opaque = self.prog.macros[m as usize][2] & MF_OPAQUE != 0;
        let classes = self.prog.macro_classes(m);
        let call_ctx = self.toks.ctx[call.path_tok as usize];
        let transp = if opaque { crate::hygiene::TRANSP_OPAQUE } else { crate::hygiene::TRANSP_SEMI };
        self.hyg.begin(m, transp, classes, call.path_tok, call_ctx).1
    }

    /// One round on the CPU. Returns `None` when nothing was expandable.
    pub fn round(&mut self, syn: &mut dyn FragParser) -> Result<Option<RoundStats>, String> {
        if self.quiescent_epoch == self.item_epoch {
            return Ok(None);
        }
        let pm_hold = self.pm.as_ref().is_some_and(|p| p.hold);
        let has_pm_parked = self.pm.as_ref().is_some_and(|p| !p.hold && !p.pm_derive_pending.is_empty());
        let attr_actionable = !self.attr_pending.is_empty() && !(self.attr_rule_names.is_empty() && pm_hold);
        if self.pending.is_empty()
            && self.derive_pending.is_empty()
            && !attr_actionable
            && self.attr_value_pending.is_empty()
            && self.unlinked.is_empty()
            && !has_pm_parked
        {
            self.quiescent_epoch = self.item_epoch;
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let calls = std::mem::take(&mut self.pending);
        let mut derives = std::mem::take(&mut self.derive_pending);
        let mut st = RoundStats { round: self.stats.len(), ..Default::default() };
        // The doc comments of `macro_rules!` calls' arguments, as `#[doc = ..]` attributes: copies made before this
        // round's outputs, so no copy sits in the range parsed below. When no `macro_rules!` attribute rules can run
        // ahead of `calls` (`no_rules_attrs`), compute call metadata, `has_docs`, and resolved macro id in one pass.
        let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
        let no_rules_attrs = self.attr_pending.is_empty() || self.attr_rule_names.is_empty();
        let pre_held = if no_rules_attrs { self.pm_held_items() } else { Default::default() };
        if no_rules_attrs && !calls.is_empty() {
            self.prescan_uses();
        }
        let n_calls = calls.len();
        let prepped = if n_calls == 0 {
            vec![]
        } else {
            self.with_renames_read(|ren| {
                self.par_map_blocks_with(
                    n_calls,
                    64,
                    n_calls / 4,
                    || super::scope::ResolveCtxMemo::with_renames(ren),
                    |memo, idx| {
                        let node = calls[idx];
                        if self.dead[node as usize] != 0 {
                            return (None, false, false, None);
                        }
                        let meta = self.call_of_node(node);
                        let docs = meta.is_some_and(|call| {
                            !(held_from != u16::MAX && self.crate_of(node) >= held_from)
                                && self.has_docs(call.args.0, call.args.1)
                        });
                        let is_held = no_rules_attrs && pre_held.contains_ancestor(&self.arena, node);
                        let res = (no_rules_attrs && !is_held).then(|| self.resolve_call_memo(node, memo)).flatten();
                        (meta, docs, is_held, res)
                    },
                )
            })
        };
        let mut doc_args: concorde_cpu::FxMap<u32, (usize, usize)> = Default::default();
        for (&node, &(meta, docs, is_held, pre)) in calls.iter().zip(&prepped) {
            if !docs {
                continue;
            }
            let Some(call) = meta else { continue };
            let m = if no_rules_attrs && !is_held { pre } else { self.resolve_call(node) };
            let Some(m) = m else { continue };
            let mut c = call;
            self.docs_as_attrs(m, &mut c);
            if c.args != call.args {
                doc_args.insert(node, c.args);
            }
        }
        let round_lo = self.toks.len();
        let mut outs: Vec<Out> = vec![];
        let mut still = vec![];
        let mut rules: Vec<(u32, u32, Call)> = vec![];
        let mut cpu_jobs: Vec<(u32, u32, Call)> = vec![];
        // Attribute macros first (the items they consume expand nothing else): those of `macro_rules!` now, proc
        // macros' in the proc-macro turn below (`attrs.rs`).
        let mut pm_jobs: Vec<(u32, u32, Call)> = vec![];
        if !no_rules_attrs {
            self.expand_attrs(&mut outs, &mut st, false);
        }
        // The items they replaced take no derive any more (their expansions are recorded at the end of the round).
        let replaced: concorde_cpu::FxSet<u32> = outs.iter().map(|o| o.node).collect();
        // Proc macros (`crate::procmacro`) go last: a round expands them only when nothing else is left (so their
        // order does not depend on when the host comes up). Nothing inside an item an attribute macro will consume
        // expands before it.
        let held = if no_rules_attrs { pre_held } else { self.pm_held_items() };
        let span = trace::span("expand: resolve calls");
        let resolved = if no_rules_attrs {
            None
        } else {
            self.prescan_uses();
            Some(self.resolve_calls(&calls, &|n| self.dead[n as usize] == 0 && !held.contains_ancestor(&self.arena, n)))
        };
        for (idx, (&node, &(meta, _, is_held, pre))) in calls.iter().zip(&prepped).enumerate() {
            let m = resolved.as_ref().map_or(pre, |r| r[idx]);
            if self.dead[node as usize] != 0 {
                continue;
            }
            if if no_rules_attrs { is_held } else { held.contains_ancestor(&self.arena, node) } {
                still.push(node);
                continue;
            }
            let Some(m) = m else {
                still.push(node);
                continue;
            };
            let Some(mut call) = meta else { continue };
            let builtin = self.macros[m as usize].builtin;
            if self.pm_is(m) {
                pm_jobs.push((node, m, call));
            } else if builtin == 0 {
                if let Some(&a) = doc_args.get(&node) {
                    call.args = a;
                }
                rules.push((node, m, call));
            } else if pm_hold && builtins::has_held_pm_arg(self, builtin, &call) {
                still.push(node);
            } else {
                cpu_jobs.push((node, m, call));
            }
        }
        drop(span);
        let tr = std::time::Instant::now();
        let span = trace::span("expand: macro_rules");
        if !rules.is_empty() {
            self.rules_on_cpu(&rules, &mut outs, &mut st);
        }
        let rules_end = std::time::Instant::now();
        st.rules_ms += (rules_end - tr).as_secs_f64() * 1e3;
        drop(span);
        let span = trace::span("expand: builtins");
        self.builtins_planned(&cpu_jobs, &mut outs, &mut st);
        let td = std::time::Instant::now();
        st.builtin_ms = (td - rules_end).as_secs_f64() * 1e3;
        drop(span);
        let span = trace::span("expand: derives");
        let can_park_pm = self.attr_rule_names.is_empty() && self.derive_rule_names.is_empty();
        if !can_park_pm
            && let Some(pm) = self.pm.as_mut()
            && !pm.pm_derive_pending.is_empty()
        {
            let mut parked = std::mem::take(&mut pm.pm_derive_pending);
            parked.append(&mut derives);
            derives = parked;
        }
        let (derives, mut derive_still): (Vec<u32>, Vec<u32>) = derives
            .into_iter()
            .filter(|&n| self.dead[n as usize] == 0 && !self.exp_of.contains_key(&n) && !replaced.contains(&n))
            .partition(|&n| !held.contains_ancestor(&self.arena, n));
        let (derives, custom, mut pm_derives) = self.classify_derives(derives);
        if !derives.is_empty() {
            let before = outs.len();
            st.failed += self.derives_on_cpu_builtin_only(&derives, &mut outs);
            st.derives += outs.len() - before;
        }
        if !custom.is_empty() {
            self.custom_derives(&custom, &mut outs, &mut st);
        }
        st.derive_ms = td.elapsed().as_secs_f64() * 1e3;
        drop(span);
        if self.pm.is_some() {
            let pm_hold = self.pm.as_ref().is_some_and(|p| p.hold);
            let pm_turn = outs.is_empty() && !pm_hold;
            if pm_turn {
                let parked = std::mem::take(&mut self.pm.as_mut().unwrap().pm_derive_pending);
                if !parked.is_empty() {
                    let mut all_pm = Vec::with_capacity(parked.len() + pm_derives.len());
                    for n in parked {
                        if self.dead[n as usize] != 0 || self.exp_of.contains_key(&n) || replaced.contains(&n) {
                            continue;
                        }
                        if held.contains_ancestor(&self.arena, n) {
                            derive_still.push(n);
                        } else {
                            all_pm.push(n);
                        }
                    }
                    all_pm.append(&mut pm_derives);
                    pm_derives = all_pm;
                }
                let _span = trace::span("expand: proc macros");
                // Attribute macros first (the items they consume expand nothing else), then calls, then derives
                // (`procmacro/turn.rs`: on the hosts at once).
                self.pm_turn(&pm_jobs, &pm_derives, &mut outs, &mut st);
            } else {
                if can_park_pm && outs.is_empty() && pm_hold {
                    self.pm.as_mut().unwrap().pm_call_pending.extend(pm_jobs.iter().map(|j| j.0));
                } else {
                    still.extend(pm_jobs.iter().map(|j| j.0));
                }
                if can_park_pm {
                    self.pm.as_mut().unwrap().pm_derive_pending.extend(pm_derives);
                } else {
                    derive_still.extend(pm_derives);
                }
            }
        }
        st.unresolved = still.len();
        self.pending = still;
        // Ahead of what this round's outputs add (`kill_scan`).
        derive_still.append(&mut self.derive_pending);
        self.derive_pending = derive_still;
        if outs.is_empty() {
            let attr_vals = self.expand_attr_values();
            // The files of `mod name;` declarations the last round's outputs made: another round expands them.
            let loaded = self.load_macro_mods(syn)?;
            if !loaded && !attr_vals {
                self.quiescent_epoch = self.item_epoch;
            }
            self.stats.push(st.clone());
            return Ok((loaded || attr_vals).then_some(st));
        }
        if !outs.is_sorted_by_key(|o| o.lo) {
            outs.sort_by_key(|o| o.lo);
        }
        let starts: Vec<u32> = outs.iter().map(|o| o.lo).collect();
        let round_hi = self.toks.len();
        st.tokens = round_hi - round_lo;
        st.expand_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = std::time::Instant::now();
        let span = trace::span("expand: parse outputs");
        // Items (a `FILE` root per output), and the statement lists of attribute macros and custom derives on items
        // in statement position (`attrs.rs`): one parse per run of outputs of one kind, in order.
        let mut runs: Vec<(usize, usize, crate::parse::Parsed)> = vec![];
        let mut j = 0;
        while j < outs.len() {
            let stmts = outs[j].stmts;
            let e = (j..outs.len()).find(|&x| outs[x].stmts != stmts).unwrap_or(outs.len());
            let (lo, hi) = (starts[j] as usize, if e < outs.len() { starts[e] as usize } else { round_hi });
            let parsed = if stmts {
                let entries = vec![crate::parse::ENTRY_STMTS; e - j];
                syn.parse_fragments(&self.toks, lo, hi, &starts[j..e], &entries)?
            } else {
                syn.parse_items(&self.toks, lo, hi, &starts[j..e])?
            };
            runs.push((j, lo, parsed));
            j = e;
        }
        st.parse_ms = t1.elapsed().as_secs_f64() * 1e3;
        drop(span);
        for (first, lo, parsed) in &runs {
            st.parse_errors += parsed.errors.len();
            for e in &parsed.errors {
                let node = outs.get(first + e.file).map_or(NONE, |o| o.scope);
                let token = e.token + *lo as u32;
                self.syntax_errors.push(SyntaxError { token, call: node, message: e.message.clone() });
                self.diags.push(Diag { node, msg: format!("parse error in expansion: {} (token {token})", e.message) });
            }
        }

        let t2 = std::time::Instant::now();
        let span = trace::span("expand: append");
        let base = self.arena.len();
        for (_, lo, parsed) in &runs {
            self.append_parsed(parsed.arena.seg(), *lo as u32, NONE);
            st.nodes += parsed.arena.len();
        }
        // A big parse's buffers (round 0's, before the parser recycles them: 1 ms of unmapping) go on a thread of
        // their own.
        if st.nodes >= DROP_BESIDE_NODES {
            self.push_bg_drop(std::thread::spawn(move || {
                let _span = trace::span("expand: drop parse (beside)");
                drop(runs);
            }));
        } else {
            drop(runs);
        }
        drop(span);
        let span = trace::span("expand: link outputs");
        // An output's first root (a statement list has several): recorded directly during the top-level walk.
        let mut root_of: Vec<u32> = vec![NONE; outs.len()];
        let mut i = base;
        let mut piece = super::body::Piece::default();
        while i < self.arena.len() {
            let j = piece.of(&starts, self.arena.tok_lo[i]);
            if outs[j].chain_of == NONE {
                self.arena.parent[i] = outs[j].node;
            }
            if root_of[j] == NONE {
                root_of[j] = i as u32;
            }
            i += (self.arena.size[i] as usize).max(1);
        }
        // One scan of each parent's tree finds all the calls it holds. Chained item calls sit at the top level of
        // the output `FILE` root (`a.children(r)`), so check direct children first (skipping `impl`/`fn` bodies in
        // O(1) via `size` and avoiding per-parent `FxMap` allocations), falling back to a full subtree scan only if
        // any call was not a direct child.
        let mut chained: Vec<(usize, usize)> = Vec::new();
        for (j, o) in outs.iter().enumerate() {
            if o.chain_of != NONE {
                chained.push((starts.partition_point(|&s| s <= o.chain_of) - 1, j));
            }
        }
        if chained.len() > 1 {
            chained.sort_unstable();
        }
        let mut direct: Vec<(u32, u32)> = Vec::new();
        let mut nodes: concorde_cpu::FxMap<u32, u32> = Default::default();
        let mut ci = 0usize;
        while ci < chained.len() {
            let pj = chained[ci].0;
            let mut ce = ci + 1;
            while ce < chained.len() && chained[ce].0 == pj {
                ce += 1;
            }
            let js = &chained[ci..ce];
            ci = ce;
            let call_tok = |a: &Arena, n: usize| {
                (a.kind(n) == crate::arena::k::MACRO_CALL)
                    .then(|| a.children(n).find(|&c| a.kind(c) == crate::arena::k::PATH_SEG).map(|c| a.tok_lo[c]))
                    .flatten()
            };
            direct.clear();
            let r_opt = (root_of[pj] != NONE).then_some(root_of[pj] as usize);
            if let Some(r) = r_opt {
                for n in self.arena.children(r) {
                    if let Some(t) = call_tok(&self.arena, n) {
                        direct.push((t, n as u32));
                    }
                }
            }
            let all_direct =
                r_opt.is_some() && js.iter().all(|&(_, j)| direct.iter().any(|&(t, _)| t == outs[j].path_tok));
            if !all_direct {
                nodes.clear();
                if let Some(r) = r_opt {
                    for n in r..self.arena.end(r) {
                        if let Some(t) = call_tok(&self.arena, n) {
                            nodes.insert(t, n as u32);
                        }
                    }
                }
            }
            for &(_, j) in js {
                let node = if all_direct {
                    direct.iter().rev().find(|&&(t, _)| t == outs[j].path_tok).unwrap().1
                } else {
                    match nodes.get(&outs[j].path_tok) {
                        Some(&n) => n,
                        None => {
                            // The parser did not see a call there: keep the tree consistent and say so.
                            self.diags.push(Diag {
                                node: outs[j].scope,
                                msg: "chained macro call not found in the tree".into(),
                            });
                            outs[pj].node
                        }
                    }
                };
                outs[j].node = node;
                if root_of[j] != NONE {
                    self.arena.parent[root_of[j] as usize] = node;
                }
            }
        }
        self.expansions.reserve(outs.len());
        self.exp_of.reserve(outs.len());
        for (o, &root) in outs.iter().zip(&root_of) {
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp {
                node: o.node,
                macro_id: o.macro_id,
                lo: o.lo,
                hi: o.hi,
                root,
                arm: o.arm,
                ctx_base: o.ctx_base,
                args: o.args,
            });
            if o.chain_of == NONE || !self.exp_of.contains_key(&o.node) {
                self.insert_exp_of(o.node, idx);
            }
        }
        for o in outs.iter_mut().filter(|o| !o.defers.is_empty() || !o.derive_defers.is_empty()) {
            let exp = self.exp_of[&o.node];
            self.push_defers(exp, o.lo, std::mem::take(&mut o.defers), &o.stack);
            self.push_derive_defers(exp, o.node, &o.derive_defers);
        }
        drop(span);
        let _span = trace::span("expand: cfg and scan");
        self.kill_scan(vec![(base, self.arena.len())]);
        st.scan_ms = t2.elapsed().as_secs_f64() * 1e3;
        self.stats.push(st.clone());
        Ok(Some(st))
    }

    pub(crate) fn truncate_toks(&mut self, n: usize) {
        self.toks.truncate(n);
    }

    /// Rounds until nothing is left to expand or `max_rounds` is reached.
    pub fn run(&mut self, syn: &mut dyn FragParser, max_rounds: usize) -> Result<usize, String> {
        let mut n = 0;
        while n < max_rounds {
            if self.round(syn)?.is_none() {
                break;
            }
            n += 1;
        }
        Ok(n)
    }
}

/// Fast byte membership test (`contains`) with 64B/16B AArch64 NEON vectorization for `has_docs`.
#[inline]
fn contains_u8_fast(haystack: &[u8], needle: u8) -> bool {
    let n = haystack.len();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    if n >= 16 && concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let p = haystack.as_ptr();
        // SAFETY: `i + 64 <= n` / `i + 16 <= n` keep all loads strictly in bounds and NEON is verified.
        unsafe {
            let v_needle = vdupq_n_u8(needle);
            while i + 64 <= n {
                let m0 = vorrq_u8(
                    vceqq_u8(vld1q_u8(p.add(i)), v_needle),
                    vceqq_u8(vld1q_u8(p.add(i + 16)), v_needle),
                );
                let m1 = vorrq_u8(
                    vceqq_u8(vld1q_u8(p.add(i + 32)), v_needle),
                    vceqq_u8(vld1q_u8(p.add(i + 48)), v_needle),
                );
                if vmaxvq_u8(vorrq_u8(m0, m1)) != 0 {
                    return true;
                }
                i += 64;
            }
            while i + 16 <= n {
                if vmaxvq_u8(vceqq_u8(vld1q_u8(p.add(i)), v_needle)) != 0 {
                    return true;
                }
                i += 16;
            }
        }
    }
    haystack[i..].contains(&needle)
}

#[cfg(test)]
mod tests {
    use super::contains_u8_fast;
    use crate::tok::kind;

    #[test]
    fn wave140_contains_u8_fast_neon_exact_across_lengths_and_positions() {
        for n in 0..=131usize {
            let mut buf = vec![kind::IDENT; n];
            assert!(!contains_u8_fast(&buf, kind::DOC), "empty hit n={n}");
            for pos in [0, 1, 15, 16, 17, 31, 32, 63, 64, 65, n.saturating_sub(1)] {
                if pos < n {
                    buf[pos] = kind::DOC;
                    assert!(contains_u8_fast(&buf, kind::DOC), "missed n={n} pos={pos}");
                    buf[pos] = kind::IDENT;
                }
            }
        }
    }
}
