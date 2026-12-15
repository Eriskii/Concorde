//! Rounds: expand every ready invocation, parse the outputs, merge them, scan what they contain.

use super::*;
use crate::builtins::{self, Call};
use crate::expand::{ExpandError, expand_rules_full_with};
use crate::parse::FragParser;
use crate::program::MF_OPAQUE;
use crate::program::Program;
use concorde_cpu::trace;

/// Expands a batch of `macro_rules!` invocations (see `gpu::GpuBackend`).
pub trait RuleBackend {
    /// `jobs`: `(macro id, argument token range)`, with the hygiene context base of each. Outputs are appended to
    /// `toks`; the result is `(arm, lo, hi)` of each job's output or `None` when the CPU has to do it.
    fn expand_batch(
        &mut self,
        prog: &Program,
        src: &Source,
        toks: &mut Toks,
        jobs: &[(u32, (u32, u32))],
        ctx_bases: &[u32],
    ) -> Result<Vec<Option<BatchOut>>, String>;
}

/// `(arm, lo, hi)` of one job's output tokens.
pub type BatchOut = (u32, u32, u32);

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
const DROP_BESIDE_NODES: usize = 1 << 17;

impl Expander {
    /// Applies cfg to and scans the crate roots, queuing everything expansion starts from.
    pub fn start(&mut self) {
        let roots: Vec<(usize, usize)> =
            self.crates.iter().map(|c| (c.root as usize, self.arena.end(c.root as usize))).collect();
        self.kill_scan(roots);
    }

    /// Queued invocations (node indices), for backends that batch them.
    pub fn pending_nodes(&self) -> Vec<u32> {
        self.pending.clone()
    }

    /// Expansions still waiting (no macro resolved yet for them).
    pub fn pending_calls(&self) -> usize {
        self.pending.len() + self.derive_pending.len()
    }

    fn call_of(&self, node: u32) -> Option<Call> {
        let a = &self.arena;
        let (mut first_seg, mut delim) = (None, None);
        for c in a.children(node as usize) {
            let kd = a.kind(c);
            if kd == crate::arena::k::DELIM {
                delim = Some(c);
            } else if first_seg.is_none() && kd == crate::arena::k::PATH_SEG {
                first_seg = Some(c);
            }
        }
        let (delim, first_seg) = (delim?, first_seg?);
        Some(Call {
            node,
            args: (a.tok_lo[delim] as usize + 1, a.tok_hi[delim] as usize - 1),
            path_tok: a.tok_lo[first_seg],
        })
    }

    /// `resolve_call` of the nodes of `calls` that `take` takes (`None` for the others), on the pool for many.
    fn resolve_calls(&self, calls: &[u32], take: &(dyn Fn(u32) -> bool + Sync)) -> Vec<Option<u32>> {
        const BLOCK: usize = 64;
        let n = calls.len();
        let mut out: Vec<Option<u32>> = vec![None; n];
        let slot_ptr = super::jobs::SyncSlotPtr::new(out.as_mut_ptr());
        let n_blocks = n.div_ceil(BLOCK);
        self.par_each(n_blocks, n / 16, |b| {
            let lo = b * BLOCK;
            let hi = (lo + BLOCK).min(n);
            let mut memo = super::scope::ResolveCtxMemo::default();
            for i in lo..hi {
                let node = calls[i];
                if take(node) {
                    let r = self.resolve_call_memo(node, &mut memo);
                    // SAFETY: block `b` exclusively owns `lo..hi` in `out`.
                    unsafe { slot_ptr.write(i, r) };
                }
            }
        });
        out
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
        let defer = defer && self.opts.defer_bodies;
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

    /// Whether tokens `lo..hi` hold a doc comment.
    pub(super) fn has_docs(&self, lo: usize, hi: usize) -> bool {
        self.toks.kind[lo..hi].contains(&kind::DOC)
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
        if !(lo..hi).any(|i| self.toks.kind[i] == kind::DOC) {
            return None;
        }
        let start = self.toks.len();
        for i in lo..hi {
            if self.toks.kind[i] != kind::DOC {
                self.toks.copy_range(i, i + 1);
                continue;
            }
            let (tlo, thi, ctx) = (self.toks.lo[i], self.toks.hi[i], self.toks.ctx[i]);
            let text = self.src.text(tlo, thi).to_vec();
            let inner = text.get(2).is_some_and(|&c| c == b'!');
            let block = text.get(1) == Some(&b'*');
            let data = if block && text.len() >= 5 { &text[3..text.len() - 2] } else { &text[3.min(text.len())..] };
            let (mut hashes, mut run) = (0usize, 0usize);
            for &c in data {
                run = match c {
                    b'"' => 1,
                    b'#' if run > 0 => run + 1,
                    _ => 0,
                };
                hashes = hashes.max(run);
            }
            let h = "#".repeat(hashes);
            let mut lit = format!("r{h}\"").into_bytes();
            lit.extend_from_slice(data);
            lit.extend_from_slice(format!("\"{h}").as_bytes());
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
        self.round_with(syn, None)
    }

    /// One round; with a backend the `macro_rules!` invocations are expanded in one batch (the builtins and derives
    /// always run on the CPU, as do the invocations the backend hands back).
    pub fn round_with(
        &mut self,
        syn: &mut dyn FragParser,
        mut backend: Option<&mut dyn RuleBackend>,
    ) -> Result<Option<RoundStats>, String> {
        if self.pending.is_empty()
            && self.derive_pending.is_empty()
            && self.attr_pending.is_empty()
            && self.unlinked.is_empty()
        {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let calls = std::mem::take(&mut self.pending);
        let derives = std::mem::take(&mut self.derive_pending);
        let mut st = RoundStats { round: self.stats.len(), ..Default::default() };
        // The doc comments of `macro_rules!` calls' arguments, as `#[doc = ..]` attributes: copies made before this
        // round's outputs, so no copy sits in the range parsed below. Compute each live call's metadata, `has_docs`
        // flag, and (when no attribute macros will mutate `dead` first) resolved macro id in one parallel pass.
        let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
        let no_attrs = self.attr_pending.is_empty();
        let pre_held = if no_attrs { self.pm_held_items() } else { Default::default() };
        if no_attrs {
            self.prescan_uses();
        }
        let n_calls = calls.len();
        let mut call_meta: Vec<Option<Call>> = vec![None; n_calls];
        let mut call_docs: Vec<bool> = vec![false; n_calls];
        let mut pre_resolved: Vec<Option<u32>> = if no_attrs { vec![None; n_calls] } else { vec![] };
        if n_calls > 0 {
            const PREP_BLOCK: usize = 64;
            let meta_ptr = super::jobs::SyncSlotPtr::new(call_meta.as_mut_ptr());
            let docs_ptr = super::jobs::SyncSlotPtr::new(call_docs.as_mut_ptr());
            let res_ptr = super::jobs::SyncSlotPtr::new(pre_resolved.as_mut_ptr());
            let n_blocks = n_calls.div_ceil(PREP_BLOCK);
            self.par_each(n_blocks, n_calls / 4, |b| {
                let lo = b * PREP_BLOCK;
                let hi = (lo + PREP_BLOCK).min(n_calls);
                let mut memo = super::scope::ResolveCtxMemo::default();
                for idx in lo..hi {
                    let node = calls[idx];
                    if self.dead[node as usize] != 0 {
                        continue;
                    }
                    if let Some(call) = self.call_of(node) {
                        // SAFETY: block `b` exclusively owns `lo..hi`.
                        unsafe { meta_ptr.write(idx, Some(call)) };
                        let skip_docs = held_from != u16::MAX && self.crate_of(node) >= held_from;
                        if !skip_docs && self.has_docs(call.args.0, call.args.1) {
                            // SAFETY: block `b` exclusively owns `lo..hi`.
                            unsafe { docs_ptr.write(idx, true) };
                        }
                    }
                    if no_attrs && !self.pm_in_held(node, &pre_held) {
                        let m = self.resolve_call_memo(node, &mut memo);
                        // SAFETY: block `b` exclusively owns `lo..hi` and `pre_resolved.len() == n_calls`.
                        unsafe { res_ptr.write(idx, m) };
                    }
                }
            });
        }
        let mut doc_args: concorde_cpu::FxMap<u32, (usize, usize)> = Default::default();
        for (idx, &node) in calls.iter().enumerate() {
            if !call_docs[idx] {
                continue;
            }
            let Some(call) = call_meta[idx] else { continue };
            let m = if no_attrs && !self.pm_in_held(node, &pre_held) {
                pre_resolved[idx]
            } else {
                self.resolve_call(node)
            };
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
        self.expand_attrs(&mut outs, &mut st, false);
        // The items they replaced take no derive any more (their expansions are recorded at the end of the round).
        let replaced: concorde_cpu::FxSet<u32> = outs.iter().map(|o| o.node).collect();
        // Proc macros (`crate::procmacro`) go last: a round expands them only when nothing else is left (so their
        // order does not depend on when the host comes up). Nothing inside an item an attribute macro will consume
        // expands before it.
        let held = if no_attrs { pre_held } else { self.pm_held_items() };
        let span = trace::span("expand: resolve calls");
        let resolved = if no_attrs {
            pre_resolved
        } else {
            self.prescan_uses();
            self.resolve_calls(&calls, &|n| self.dead[n as usize] == 0 && !self.pm_in_held(n, &held))
        };
        for ((node, m), meta) in calls.into_iter().zip(resolved).zip(call_meta) {
            if self.dead[node as usize] != 0 {
                continue;
            }
            if self.pm_in_held(node, &held) {
                still.push(node);
                continue;
            }
            let Some(m) = m else {
                still.push(node);
                continue;
            };
            let Some(mut call) = meta else { continue };
            if self.pm_is(m) {
                pm_jobs.push((node, m, call));
            } else if self.macros[m as usize].builtin == 0 {
                if let Some(&a) = doc_args.get(&node) {
                    call.args = a;
                }
                rules.push((node, m, call));
            } else {
                cpu_jobs.push((node, m, call));
            }
        }
        drop(span);
        let tr = std::time::Instant::now();
        let span = trace::span("expand: macro_rules");
        if let Some(b) = backend.as_mut() {
            let bases: Vec<u32> = rules.iter().map(|(_, m, call)| self.begin_rules(*m, call)).collect();
            let jobs: Vec<(u32, (u32, u32))> =
                rules.iter().map(|(_, m, c)| (*m, (c.args.0 as u32, c.args.1 as u32))).collect();
            let res = b.expand_batch(&self.prog, &self.src, &mut self.toks, &jobs, &bases)?;
            for (j, (node, m, call)) in rules.iter().enumerate() {
                match res[j] {
                    Some((arm, lo, hi)) => {
                        let args = (call.args.0 as u32, call.args.1 as u32);
                        outs.push(Out::new(lo, hi, *node, *m, arm, bases[j], args));
                        st.invocations += 1;
                    }
                    None => {
                        // The backend could not do it (a capacity, `${concat}`, or no arm matched): the CPU path
                        // either succeeds or reports the failure.
                        let start = self.toks.len();
                        match self.expand_call(*m, call, Some(bases[j]), false) {
                            Ok(arm) => {
                                outs.push(self.out_of(start, *node, *m, arm));
                                st.invocations += 1;
                                st.fallbacks += 1;
                            }
                            Err(msg) => {
                                self.truncate_toks(start);
                                self.diags.push(Diag { node: *node, msg });
                                st.failed += 1;
                            }
                        }
                    }
                }
            }
        } else if !rules.is_empty() {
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
        let (derives, mut derive_still): (Vec<u32>, Vec<u32>) = derives
            .into_iter()
            .filter(|&n| self.dead[n as usize] == 0 && !self.exp_of.contains_key(&n) && !replaced.contains(&n))
            .partition(|&n| !self.pm_in_held(n, &held));
        let (derives, custom, pm_derives) = self.classify_derives(derives);
        if !derives.is_empty() {
            let before = outs.len();
            st.failed += self.derives_on_cpu(&derives, &mut outs);
            st.derives += outs.len() - before;
        }
        if !custom.is_empty() {
            self.custom_derives(&custom, &mut outs, &mut st);
        }
        st.derive_ms = td.elapsed().as_secs_f64() * 1e3;
        drop(span);
        if self.pm.is_some() {
            let pm_turn = outs.is_empty() && self.pm.as_ref().is_some_and(|p| !p.hold);
            if pm_turn {
                let _span = trace::span("expand: proc macros");
                // Attribute macros first (the items they consume expand nothing else), then calls, then derives
                // (`procmacro/turn.rs`: on the hosts at once).
                self.pm_turn(&pm_jobs, &pm_derives, &mut outs, &mut st);
            } else {
                still.extend(pm_jobs.iter().map(|j| j.0));
                derive_still.extend(pm_derives);
            }
        }
        st.unresolved = still.len();
        self.pending = still;
        // Ahead of what this round's outputs add (`kill_scan`).
        derive_still.append(&mut self.derive_pending);
        self.derive_pending = derive_still;
        if outs.is_empty() {
            // The files of `mod name;` declarations the last round's outputs made: another round expands them.
            let loaded = self.load_macro_mods(syn)?;
            self.stats.push(st.clone());
            return Ok(loaded.then_some(st));
        }
        outs.sort_by_key(|o| o.lo);
        let starts: Vec<u32> = outs.iter().map(|o| o.lo).collect();
        let jobs: Vec<(u32, u32, u32)> = outs.iter().map(|o| (o.scope, o.macro_id, o.arm)).collect();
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
                let node = jobs.get(first + e.file).map_or(NONE, |j| j.0);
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
        let mut exp_roots: Vec<(usize, usize)> = vec![]; // (job, root)
        let mut i = base;
        let mut cur_start = 0usize;
        while i < self.arena.len() {
            let tl = self.arena.tok_lo[i];
            if starts[cur_start] <= tl {
                while cur_start + 1 < starts.len() && starts[cur_start + 1] <= tl {
                    cur_start += 1;
                }
            } else {
                cur_start = starts.partition_point(|&s| s <= tl) - 1;
            }
            let j = cur_start;
            if outs[j].chain_of == NONE {
                self.arena.parent[i] = outs[j].node;
            }
            exp_roots.push((j, i));
            i += (self.arena.size[i] as usize).max(1);
        }
        // Chained calls: find each one in the tree of the expansion that holds it (parents come first). An
        // expansion with no tokens has no tree but its call must be found all the same.
        // An output's first root (a statement list has several).
        let mut root_of: Vec<u32> = vec![NONE; outs.len()];
        for &(j, root) in &exp_roots {
            if root_of[j] == NONE {
                root_of[j] = root as u32;
            }
        }
        // One scan of each parent's tree finds all the calls it holds. Chained item calls sit at the top level of
        // the output `FILE` root (`a.children(r)`), so check direct children first (skipping `impl`/`fn` bodies in
        // O(1) via `size` and avoiding per-parent `FxMap` allocations), falling back to a full subtree scan only if
        // any call was not a direct child.
        let mut by_parent: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (j, o) in outs.iter().enumerate() {
            if o.chain_of != NONE {
                by_parent.entry(starts.partition_point(|&s| s <= o.chain_of) - 1).or_default().push(j);
            }
        }
        let mut direct: Vec<(u32, u32)> = Vec::new();
        for (pj, js) in by_parent {
            direct.clear();
            let r_opt = (root_of[pj] != NONE).then_some(root_of[pj] as usize);
            if let Some(r) = r_opt {
                let a = &self.arena;
                for n in a.children(r) {
                    if a.kind(n) == crate::arena::k::MACRO_CALL
                        && let Some(c) = a.children(n).find(|&c| a.kind(c) == crate::arena::k::PATH_SEG)
                    {
                        direct.push((a.tok_lo[c], n as u32));
                    }
                }
            }
            let all_direct = r_opt.is_some()
                && js.iter().all(|&j| {
                    let pt = outs[j].path_tok;
                    direct.iter().any(|&(t, _)| t == pt)
                });
            if all_direct {
                for j in js {
                    let pt = outs[j].path_tok;
                    let node = direct.iter().rev().find(|&&(t, _)| t == pt).unwrap().1;
                    outs[j].node = node;
                    if root_of[j] != NONE {
                        self.arena.parent[root_of[j] as usize] = node;
                    }
                }
                continue;
            }
            let mut nodes: concorde_cpu::FxMap<u32, u32> = Default::default();
            if let Some(r) = r_opt {
                let a = &self.arena;
                for n in r..a.end(r) {
                    if a.kind(n) == crate::arena::k::MACRO_CALL
                        && let Some(c) = a.children(n).find(|&c| a.kind(c) == crate::arena::k::PATH_SEG)
                    {
                        nodes.insert(a.tok_lo[c], n as u32);
                    }
                }
            }
            for j in js {
                let node = match nodes.get(&outs[j].path_tok) {
                    Some(&n) => n,
                    None => {
                        // The parser did not see a call there: keep the tree consistent and say so.
                        self.diags
                            .push(Diag { node: outs[j].scope, msg: "chained macro call not found in the tree".into() });
                        outs[pj].node
                    }
                };
                outs[j].node = node;
                if root_of[j] != NONE {
                    self.arena.parent[root_of[j] as usize] = node;
                }
            }
        }
        let first_exp = self.expansions.len();
        for o in outs.iter() {
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp {
                node: o.node,
                macro_id: o.macro_id,
                lo: o.lo,
                hi: o.hi,
                root: NONE,
                arm: o.arm,
                ctx_base: o.ctx_base,
                args: o.args,
            });
            if o.chain_of == NONE || !self.exp_of.contains_key(&o.node) {
                self.exp_of.insert(o.node, idx);
            }
        }
        for o in outs.iter_mut().filter(|o| !o.defers.is_empty() || !o.derive_defers.is_empty()) {
            let exp = self.exp_of[&o.node];
            self.push_defers(exp, o.lo, std::mem::take(&mut o.defers), &o.stack);
            self.push_derive_defers(exp, o.node, &o.derive_defers);
        }
        for (j, &root) in root_of.iter().enumerate() {
            self.expansions[first_exp + j].root = root;
        }
        drop(span);
        let _span = trace::span("expand: cfg and scan");
        self.kill_scan(vec![(base, self.arena.len())]);
        st.scan_ms = t2.elapsed().as_secs_f64() * 1e3;
        self.stats.push(st.clone());
        Ok(Some(st))
    }

    pub(crate) fn truncate_toks(&mut self, n: usize) {
        self.toks.kind.truncate(n);
        self.toks.flags.truncate(n);
        self.toks.lo.truncate(n);
        self.toks.hi.truncate(n);
        self.toks.aux.truncate(n);
        self.toks.ctx.truncate(n);
    }

    /// Rounds until nothing is left to expand or `max_rounds` is reached.
    pub fn run(&mut self, syn: &mut dyn FragParser, max_rounds: usize) -> Result<usize, String> {
        self.run_with(syn, max_rounds, None)
    }

    pub fn run_with(
        &mut self,
        syn: &mut dyn FragParser,
        max_rounds: usize,
        mut backend: Option<&mut dyn RuleBackend>,
    ) -> Result<usize, String> {
        let mut n = 0;
        while n < max_rounds {
            let b = backend.as_mut().map(|b| &mut **b as &mut dyn RuleBackend);
            if self.round_with(syn, b)?.is_none() {
                break;
            }
            n += 1;
        }
        Ok(n)
    }
}
