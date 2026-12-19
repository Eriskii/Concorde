//! The macro calls found in parsed bodies, one round at a time (`Expander::expand_in_bodies`). The result must be what
//! expanding every call on its own, in node order, gives: each call allocates hygiene contexts and appends its output
//! tokens as it goes, and builtins also intern symbols and add source text. So:
//!
//! 1. The calls are *planned* on the pool (nothing is written), each with the context base it will get, predicted from
//!    the calls before it: a `macro_rules!` call takes one context per class of its macro (match and transcribe,
//!    `jobs.rs`), a builtin one (`Emit::new`; `builtins::plan_builtin` records its tokens, the symbols it interns, the
//!    text it adds to the source and its format record), `cfg_select!`, `include!` and the `asm!`s none (they are
//!    not planned).
//! 2. Every call is then committed in node order on this thread: a `macro_rules!` call takes its contexts, a builtin
//!    applies its effects (`Expander::apply_effects`: contexts, symbols, source text, format record), and each output
//!    gets its place at the end of the token buffer. A call whose real base is not the predicted one (a builtin that
//!    failed before taking its context) is expanded on this thread, and the calls after it are planned again from
//!    there; the calls the planner hands back (`${concat(..)}`, failures) and the item-position builtins are expanded
//!    on this thread too, after the outputs placed before them are written.
//! 3. The outputs placed are written in parallel (`flush`).
//!
//! Plans depend only on the macro, the argument tokens (all older than the round's output) and the context base, and
//! the effects are applied in call order, so the tokens, contexts, symbols and source come out byte-identical to the
//! serial order.

use super::jobs::{Planned, RuleJob, SyncSlotPtr};
use super::outs::Out;
use super::*;
use crate::builtins::{self, BuiltinPlan, Call};
use crate::parse::FragParser;
use crate::plan::{Cols, PlanOut, write_plan_raw_rebased};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Calls planned in one pass: keeps peak transient `PlanOut` memory bounded on 380-crate graphs while still planning
/// the entire std graph's first body round (7,333 calls) in a single pass.
const PLAN_CHUNK: usize = 1 << 14;

/// Outputs of fewer tokens than this are written on the calling thread (`flush`).
const FLUSH_PAR_TOKENS: usize = 1 << 15;

/// One macro call of a round: its node, macro, arguments and the parser entry of its output. An attribute macro on a
/// statement or an expression (`attr`: its attribute node, `call.args` the attribute's content) is one too.
struct BodyCall {
    node: u32,
    m: u32,
    call: Call,
    entry: u32,
    attr: u32,
    has_docs: bool,
}

/// Contexts a builtin call takes (see `builtins::expand_builtin`): one for those that emit through `Emit`, none for
/// the item-position ones and for the ones not implemented (they fail first).
/// A builtin's plan that found a macro call among its arguments: it is expanded in place instead
/// (`builtins::expand_builtin` expands such calls first).
fn eager(r: &Result<(), String>) -> bool {
    r.as_ref().is_err_and(|e| e.starts_with(builtins::EAGER))
}

fn builtin_ctxs(id: u32) -> u32 {
    use builtins::*;
    match id {
        BI_CFG_SELECT | BI_INCLUDE | BI_GLOBAL_ASM | BI_ASM | BI_NAKED_ASM => 0,
        BI_STRINGIFY | BI_CONCAT | BI_CFG | BI_LINE | BI_COLUMN | BI_FILE | BI_MODULE_PATH | BI_ENV | BI_OPTION_ENV
        | BI_INCLUDE_STR | BI_INCLUDE_BYTES | BI_CONCAT_IDENTS | BI_COMPILE_ERROR | BI_FORMAT_ARGS
        | BI_FORMAT_ARGS_NL | BI_CONST_FORMAT_ARGS | BI_CORE_PANIC | BI_STD_PANIC | BI_UNREACHABLE | BI_ASSERT
        | BI_CONCAT_BYTES | BI_TRACE_MACROS | BI_LOG_SYNTAX | BI_ITER | BI_QUOTE => 1,
        _ => 0,
    }
}

/// The plan of one call of a round (`plan_calls` / `builtins_planned`).
enum CallPlan {
    Rules(Planned),
    /// A builtin's plan, and whether it failed (its effects up to the failure are applied all the same).
    Builtin(BuiltinPlan, Result<(), String>),
    /// A pre-read `include!()` file (lexed together in one `CpuLexer` batch by `builtins_planned`).
    Include(Result<(std::path::PathBuf, Vec<u8>), String>),
}

/// An output placed at the end of the token buffer, to be written by `flush`: its first token and what it is (a
/// rule plan or a builtin plan with its resolved texts and `(old_base, new_base)` context rebase applied in parallel).
pub(super) enum Placed {
    Rules(PlanOut, u32, u32),
    Builtin(BuiltinPlan, Vec<(u32, u32)>, u32, u32),
}

/// What a macro node of a round is: dead or expanded already, a call whose macro is not defined yet, or a call.
#[derive(Default)]
enum Found {
    #[default]
    Skip,
    Later,
    Call(BodyCall),
}

/// Macro nodes per unit of work of the resolution, and what one counts for in `Expander::par`'s threshold.
const RESOLVE_BLOCK: usize = 64;
const PAR_PER_BLOCK: usize = 16;

impl Expander {
    /// Macro node `node` of a round (read-only: the round's nodes are resolved on the pool).
    fn found(&self, node: u32, memo: &mut super::scope::ResolveCtxMemo) -> Found {
        if self.dead[node as usize] != 0 || self.exp_of.contains_key(&node) {
            return Found::Skip;
        }
        // Proc macros: an attribute macro on a statement or expression goes first, and nothing inside it before it.
        // While the invocations are held (`pm_hold`: the host is not up yet) they wait in the queue.
        let held = self.pm.as_ref().is_some_and(|p| p.hold);
        if let Some(pm) = self.pm.as_ref().filter(|p| !p.body_targets.is_empty()) {
            if pm.body_targets.contains(&node) && held {
                return Found::Later;
            }
            if pm.body_targets.contains(&node)
                && let Some((attr, m, args, entry)) = self.pm_body_attr(node as usize)
            {
                let call = Call { node, args, path_tok: args.0 as u32 };
                return Found::Call(BodyCall { node, m, call, entry, attr, has_docs: false });
            }
            let p = self.arena.parent[node as usize];
            if p != NONE && self.pm_in_held(p, &pm.body_targets) {
                return Found::Later;
            }
        }
        let Some(m) = self.resolve_call_memo(node, memo) else { return Found::Later };
        if held && self.pm_is(m) {
            return Found::Later;
        }
        let Some(call) = self.call_of_node(node) else { return Found::Skip };
        let entry = match self.arena.kind(node as usize) {
            k::TY_MACRO => crate::parse::ENTRY_TYPE,
            k::PAT_MACRO => crate::parse::ENTRY_PAT,
            k::STMT_MACRO => crate::parse::ENTRY_STMTS,
            _ => {
                let p = self.arena.parent[node as usize];
                let whole_stmt = p != NONE && matches!(self.arena.kind(p as usize), 101 | 102);
                if whole_stmt { crate::parse::ENTRY_STMTS } else { crate::parse::ENTRY_EXPR }
            }
        };
        let has_docs = self.macros[m as usize].builtin == 0
            && !self.pm_is(m)
            && self.has_docs(call.args.0, call.args.1);
        Found::Call(BodyCall { node, m, call, entry, attr: NONE, has_docs })
    }

    /// Expands the macro invocations `nodes` (found in parsed bodies): one unit each, parsed with the entry of its
    /// position, linked under its node.
    pub(super) fn expand_macro_nodes(
        &mut self,
        syn: &mut dyn FragParser,
        nodes: Vec<u32>,
        st: &mut BodyStats,
    ) -> Result<(), String> {
        let mut nodes = nodes;
        if self.pm.as_ref().is_some_and(|p| !p.body_targets.is_empty()) {
            // A macro statement an attribute macro stands on is queued twice (as a call and as the attribute's target).
            let mut seen = concorde_cpu::FxSet::default();
            nodes.retain(|&n| seen.insert(n));
        }
        let span = concorde_cpu::trace::span("bodies: resolve macro calls");
        self.prescan_uses();
        let mut calls: Vec<BodyCall> = vec![];
        if nodes.len() < 4 * RESOLVE_BLOCK {
            let mut memo = super::scope::ResolveCtxMemo::default();
            for node in nodes {
                match self.found(node, &mut memo) {
                    Found::Skip => {}
                    Found::Later => self.body_pending.push(node),
                    Found::Call(c) => calls.push(c),
                }
            }
        } else {
            // Resolved on the pool into disjoint slots (zero mutexes), then taken in node order.
            let n = nodes.len();
            let mut found: Vec<Found> = (0..n).map(|_| Found::Skip).collect();
            let slot_ptr = SyncSlotPtr::new(found.as_mut_ptr());
            let n_blocks = n.div_ceil(RESOLVE_BLOCK);
            self.par_each(n_blocks, n_blocks * PAR_PER_BLOCK, |b| {
                let lo_i = b * RESOLVE_BLOCK;
                let hi_i = (lo_i + RESOLVE_BLOCK).min(n);
                let mut memo = super::scope::ResolveCtxMemo::default();
                for idx in lo_i..hi_i {
                    let f = self.found(nodes[idx], &mut memo);
                    // SAFETY: block `b` exclusively owns `lo_i..hi_i` in `found`.
                    unsafe { slot_ptr.write(idx, f) };
                }
            });
            for (node, f) in nodes.into_iter().zip(found) {
                match f {
                    Found::Skip => {}
                    Found::Later => self.body_pending.push(node),
                    Found::Call(c) => calls.push(c),
                }
            }
        }
        // Doc comments in `macro_rules!` arguments as `#[doc = ..]` attributes (`docs_as_attrs`), copied before the
        // outputs (`lo..`, parsed below). `has_docs` was computed in parallel during `found`.
        for c in calls.iter_mut() {
            if c.has_docs {
                let mut call = c.call;
                self.docs_as_attrs(c.m, &mut call);
                c.call = call;
            }
        }
        let lo = self.toks.len();
        drop(span);
        let mut starts: Vec<u32> = Vec::with_capacity(calls.len());
        let mut entries: Vec<u32> = Vec::with_capacity(calls.len());
        let mut jobs: Vec<(u32, u32, u32, Option<u32>)> = Vec::with_capacity(calls.len()); // (node, macro, arm, format record)
        self.hyg.expn.reserve(calls.len());
        self.hyg.ctx.reserve(calls.len());
        // Pre-batch all body proc-macro calls across all hosts in one parallel `expand_many` call instead of
        // running them one-by-one serially inside the commit loop.
        let mut pm_pre: concorde_cpu::FxMap<usize, (crate::procmacro::PmDecl, Result<crate::procmacro::PmOut, String>)> =
            Default::default();
        if self.pm.is_some() {
            let mut pm_idxs: Vec<usize> = vec![];
            let mut pm_batch: Vec<(u32, u32, Call, u32)> = vec![];
            for (idx, c) in calls.iter().enumerate() {
                if self.pm_is(c.m) {
                    pm_idxs.push(idx);
                    pm_batch.push((c.node, c.m, c.call, c.attr));
                }
            }
            if pm_batch.len() >= 2 {
                let _span = concorde_cpu::trace::span_with(|| format!("bodies: proc macros ({})", pm_batch.len()));
                for (idx, entry) in pm_idxs.into_iter().zip(self.pm_run_body_batch(&pm_batch)) {
                    if let Some(v) = entry {
                        pm_pre.insert(idx, v);
                    }
                }
            }
        }
        // Fast serial path for tiny tail body rounds (< 16 calls, no proc macros): avoids allocating `plan_calls`
        // scratch/mutexes/boxes/flush buffers and reuses `self.scr` directly (byte-identical to `plan_calls` + `flush`).
        if calls.len() < 16 && self.pm.is_none() {
            let t = std::time::Instant::now();
            for c in &calls {
                let start = self.toks.len();
                self.last_format = None;
                match self.expand_call(c.m, &c.call, None, false) {
                    Ok(arm) => {
                        starts.push(start as u32);
                        entries.push(c.entry);
                        jobs.push((c.node, c.m, arm, self.last_format.take()));
                        st.invocations += 1;
                    }
                    Err(msg) => {
                        if self.toks.len() > start {
                            self.truncate_toks(start);
                        }
                        self.diags.push(Diag { node: c.node, msg });
                        st.failed += 1;
                    }
                }
            }
            st.builtin_ms += t.elapsed().as_secs_f64() * 1e3;
        } else {
        // Builtins look symbols up while they are planned.
        self.syms.prepare(&self.src);
        let mut k = 0;
        // Each pass plans up to `PLAN_CHUNK` calls from `k` on and commits all of them in order. When an earlier call
        // shifts `hyg.ctx.len()` (e.g. an eager `concat!(m!(), ..)` or proc macro), subsequent pre-planned calls
        // rebase their synthesized context base in parallel during `flush` instead of mutating plans serially.
        while k < calls.len() {
            let t = std::time::Instant::now();
            let span = concorde_cpu::trace::span_with(|| format!("bodies: plan macro calls ({})", calls.len() - k));
            let (mut plans, bases) = self.plan_calls(&calls[k..calls.len().min(k + PLAN_CHUNK)], k, &pm_pre);
            drop(span);
            st.rules_ms += t.elapsed().as_secs_f64() * 1e3;
            st.planned_passes += 1;
            let t = std::time::Instant::now();
            let span = concorde_cpu::trace::span("bodies: commit macro calls");
            let mut placed: Vec<(usize, Placed)> = Vec::with_capacity(plans.len());
            let mut end = self.toks.len();
            let from = k;
            for (i, c) in calls[from..from + plans.len()].iter().enumerate() {
                let global_i = from + i;
                k += 1;
                let start = end;
                self.last_format = None;
                let r = if self.pm_is(c.m) {
                    // A proc macro: flush prior outputs, then commit the pre-batched result (or run in place).
                    self.flush(&mut placed, end);
                    let r = if let Some((decl, out)) = pm_pre.remove(&global_i) {
                        self.pm_commit_body_batched(c.node, c.attr, decl, out).map(|_| 0)
                    } else {
                        match c.attr {
                            NONE => self.pm_bang(c.node, c.m, &c.call).map(|_| 0),
                            attr => self.pm_body_attr_run(c.node, c.m, attr, c.call.args).map(|_| 0),
                        }
                    };
                    end = self.toks.len();
                    r
                } else if self.macros[c.m as usize].builtin != 0 {
                    match plans[i].take() {
                        Some(CallPlan::Builtin(p, r)) if !eager(&r) => {
                            self.commit_builtin_plan(p, r, start, &mut end, &mut placed)
                        }
                        _ => {
                            // Not planned (`cfg_select!`, `include!`, the `asm!`s) or eager macro arguments: in place.
                            self.flush(&mut placed, end);
                            let r = self.expand_call(c.m, &c.call, None, false);
                            end = self.toks.len();
                            r
                        }
                    }
                } else {
                    let base = self.begin_rules(c.m, &c.call);
                    match plans[i].take() {
                        Some(CallPlan::Rules(Planned::Done { arm, plan })) => {
                            end += plan.n_tok as usize;
                            placed.push((start, Placed::Rules(plan, bases[i], base)));
                            Ok(arm)
                        }
                        _ => {
                            st.serial_rules += 1;
                            self.flush(&mut placed, end);
                            let r = self.expand_call(c.m, &c.call, Some(base), false);
                            end = self.toks.len();
                            r
                        }
                    }
                };
                match r {
                    Ok(arm) => {
                        starts.push(start as u32);
                        entries.push(c.entry);
                        jobs.push((c.node, c.m, arm, self.last_format.take()));
                        st.invocations += 1;
                    }
                    Err(msg) => {
                        // Only a call expanded in place has tokens out (`end` then is the buffer's end).
                        if self.toks.len() > start {
                            self.truncate_toks(start);
                        }
                        end = start;
                        self.diags.push(Diag { node: c.node, msg });
                        st.failed += 1;
                    }
                }
            }
            drop(span);
            let span = concorde_cpu::trace::span("bodies: write macro outputs");
            self.flush(&mut placed, end);
            drop(span);
            st.builtin_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        }
        if jobs.is_empty() {
            return Ok(());
        }
        self.strip_trailing_expr_semis(lo, &mut starts, &entries);
        let hi = self.toks.len();
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span_with(|| format!("bodies: parse macro outputs ({} tokens)", hi - lo));
        let parsed = syn.parse_fragments(&self.toks, lo, hi, &starts, &entries)?;
        drop(span);
        st.out_parse_ms += t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let _span = concorde_cpu::trace::span("bodies: link macro outputs");
        for e in &parsed.errors {
            let node = jobs.get(e.file).map_or(NONE, |j| j.0);
            self.syntax_errors.push(SyntaxError { token: e.token + lo as u32, call: node, message: e.message.clone() });
            self.diags.push(Diag {
                node,
                msg: format!("parse error in expansion: {} (token {})", e.message, e.token + lo as u32),
            });
        }
        let (base, roots) = self.append_parsed_roots(parsed.arena.seg(), lo as u32, NONE);
        let first_exp = self.expansions.len();
        self.exp_of.reserve(jobs.len());
        self.expansions.reserve(jobs.len());
        for &(node, m, arm, _) in &jobs {
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp { node, macro_id: m, lo: 0, hi: 0, root: NONE, arm, ctx_base: 0, args: (0, 0) });
            self.exp_of.insert(node, idx);
        }
        // The roots are the nodes the parser gave no parent (collected during `append_parsed_roots`).
        let mut piece = super::body::Piece::default();
        for i in roots {
            let i = i as usize;
            let j = piece.of(&starts, self.arena.tok_lo[i]);
            self.arena.parent[i] = jobs[j].0;
            if self.expansions[first_exp + j].root == NONE {
                self.expansions[first_exp + j].root = i as u32;
            }
            if self.macros[jobs[j].1 as usize].builtin == builtins::BI_ITER {
                self.mark_gen_closure(i);
            }
            if let Some(f) = jobs[j].3 {
                // The array of arguments becomes the `format_args` node.
                if let Some(arr) =
                    (i..self.arena.end(i).min(self.arena.len())).find(|&n| self.arena.kind(n) == k::E_ARRAY)
                {
                    self.arena.head[arr] = k::E_FORMAT_ARGS as u32;
                    self.arena.payload[arr] = f;
                }
            }
        }
        self.kill_scan(vec![(base, self.arena.len())]);
        st.link_ms += t.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Strips a single optional trailing `;` from any `ENTRY_EXPR` macro output in `lo..self.toks.len()` (matching
    /// rustc's expr-position macro expansion, e.g. `alloc-no-stdlib`'s `define_allocator_memory_pool!` ending in
    /// `[$default; $size];`). Zero-allocation O(n_calls) fast-exit when no expr output ends with `;`.
    fn strip_trailing_expr_semis(&mut self, lo: usize, starts: &mut [u32], entries: &[u32]) {
        let n = starts.len();
        let hi = self.toks.len();
        let trailing_semi = |toks: &Toks, a: usize, b: usize| -> Option<usize> {
            let mut i = b;
            while i > a && toks.kind[i - 1] == kind::DOC {
                i -= 1;
            }
            (i > a + 1 && toks.kind[i - 1] == kind::PUNCT && toks.aux[i - 1] == b';' as u32).then_some(i - 1)
        };
        let any = (0..n).any(|j| {
            if entries[j] != crate::parse::ENTRY_EXPR {
                return false;
            }
            let a = starts[j] as usize;
            let b = if j + 1 < n { starts[j + 1] as usize } else { hi };
            trailing_semi(&self.toks, a, b).is_some()
        });
        if !any {
            return;
        }
        let mut dst = lo;
        for j in 0..n {
            let a = starts[j] as usize;
            let b = if j + 1 < n { starts[j + 1] as usize } else { hi };
            let drop_idx =
                if entries[j] == crate::parse::ENTRY_EXPR { trailing_semi(&self.toks, a, b) } else { None };
            starts[j] = dst as u32;
            let copy = |t: &mut Toks, src_lo: usize, src_hi: usize, dst: &mut usize| {
                let len = src_hi - src_lo;
                if len == 0 {
                    return;
                }
                if *dst != src_lo {
                    t.kind.copy_within(src_lo..src_hi, *dst);
                    t.flags.copy_within(src_lo..src_hi, *dst);
                    t.lo.copy_within(src_lo..src_hi, *dst);
                    t.hi.copy_within(src_lo..src_hi, *dst);
                    t.aux.copy_within(src_lo..src_hi, *dst);
                    t.ctx.copy_within(src_lo..src_hi, *dst);
                }
                *dst += len;
            };
            match drop_idx {
                Some(k) => {
                    copy(&mut self.toks, a, k, &mut dst);
                    copy(&mut self.toks, k + 1, b, &mut dst);
                }
                None => copy(&mut self.toks, a, b, &mut dst),
            }
        }
        self.toks.truncate(dst);
    }

    /// Flags the closure an `iter!` expanded to (output root `root`, the closure itself or, in statement position,
    /// its statement) as a `gen` coroutine-closure (`builtins/iter.rs`).
    fn mark_gen_closure(&mut self, root: usize) {
        let mut n = root;
        if matches!(self.arena.kind(n), k::STMT_EXPR | k::STMT_SEMI) {
            match self.arena.children(n).find(|&c| self.arena.kind(c) != k::ATTR) {
                Some(c) => n = c,
                None => return,
            }
        }
        if self.arena.kind(n) == k::E_CLOSURE {
            self.arena.head[n] |= crate::arena::F_GEN << 16;
        }
    }

    /// The plans of `calls` (`None` for the item-position builtins), made on the pool with the context base each is
    /// predicted to get (see the module comment), and those bases.
    fn plan_calls(
        &self,
        calls: &[BodyCall],
        from: usize,
        pm_pre: &concorde_cpu::FxMap<usize, (crate::procmacro::PmDecl, Result<crate::procmacro::PmOut, String>)>,
    ) -> (Vec<Option<CallPlan>>, Vec<u32>) {
        let mut next = self.hyg.ctx.len() as u32;
        let mut bases = Vec::with_capacity(calls.len());
        let mut jobs: Vec<RuleJob> = vec![];
        let mut which: Vec<usize> = vec![];
        let mut built: Vec<usize> = vec![];
        for (i, c) in calls.iter().enumerate() {
            bases.push(next);
            let info = &self.macros[c.m as usize];
            // A proc macro is expanded in place (or already had its `CTXS` contexts allocated in `pm_run_body_batch`).
            if self.pm_is(c.m) {
                if !pm_pre.contains_key(&(from + i)) {
                    next += crate::procmacro::CTXS;
                }
                continue;
            }
            if info.builtin != 0 {
                if !builtins::is_item(info.builtin) {
                    built.push(i);
                }
                next += builtin_ctxs(info.builtin);
                continue;
            }
            jobs.push(RuleJob { node: c.node, scope: c.node, chain_of: NONE, m: c.m, call: c.call, ctx_base: next });
            which.push(i);
            next += self.prog.macro_classes(c.m).len() as u32;
        }
        // The builtins in the same pool job, blocks of them claimed as workers go (small blocks: a `format_args!`
        // takes microseconds to plan, and blocks of 64 kept an item round's few hundred builtins on four threads).
        const BLOCK: usize = 8;
        let n_blocks = built.len().div_ceil(BLOCK);
        let mut built_plans: Vec<Option<CallPlan>> = (0..built.len()).map(|_| None).collect();
        let slot_ptr = SyncSlotPtr::new(built_plans.as_mut_ptr());
        let claim = AtomicUsize::new(0);
        let work = || {
            loop {
                let b = claim.fetch_add(1, Ordering::Relaxed);
                if b >= n_blocks {
                    break;
                }
                let lo_k = b * BLOCK;
                let hi_k = (lo_k + BLOCK).min(built.len());
                for k in lo_k..hi_k {
                    let i = built[k];
                    let c = &calls[i];
                    let mut p = BuiltinPlan::new(bases[i]);
                    let r = builtins::plan_builtin(self, c.m, self.macros[c.m as usize].builtin, &c.call, &mut p);
                    // SAFETY: block `b` exclusively owns `lo_k..hi_k` in `built_plans`.
                    unsafe { slot_ptr.write(k, Some(CallPlan::Builtin(p, r))) };
                }
            }
        };
        let mut plans: Vec<Option<CallPlan>> = (0..calls.len()).map(|_| None).collect();
        for (p, i) in self.plan_jobs_and(&jobs, false, built.len(), &work).into_iter().zip(which) {
            plans[i] = Some(CallPlan::Rules(p));
        }
        for (p, &i) in built_plans.into_iter().zip(&built) {
            plans[i] = p;
        }
        (plans, bases)
    }

    /// The builtin calls `calls` (`(node, macro, call)`) of an item round, expanded in order as `expand_call` would
    /// (contexts, symbols, source, tokens), but planned on the pool first and their outputs written together; an
    /// output record each is pushed to `outs`.
    pub(super) fn builtins_planned(&mut self, calls: &[(u32, u32, Call)], outs: &mut Vec<Out>, st: &mut RoundStats) {
        if calls.is_empty() {
            return;
        }
        // Plans for context bases predicted from the calls before (as `plan_calls` does).
        let mut next = self.hyg.ctx.len() as u32;
        let mut bases = Vec::with_capacity(calls.len());
        for &(_, m, _) in calls {
            bases.push(next);
            next += builtin_ctxs(self.macros[m as usize].builtin);
        }
        self.syms.prepare(&self.src);
        // Blocks of 64 kept round 0's builtins on four threads (0.5 ms each).
        const BLOCK: usize = 8;
        let n_blocks = calls.len().div_ceil(BLOCK);
        let mut plans: Vec<Option<CallPlan>> = (0..calls.len()).map(|_| None).collect();
        let slot_ptr = SyncSlotPtr::new(plans.as_mut_ptr());
        self.par_each(n_blocks, calls.len(), |b| {
            let lo_i = b * BLOCK;
            let hi_i = (lo_i + BLOCK).min(calls.len());
            for i in lo_i..hi_i {
                let (_, m, call) = calls[i];
                let id = self.macros[m as usize].builtin;
                if id == builtins::BI_INCLUDE {
                    let r = builtins::read_include(self, &call);
                    // SAFETY: block `b` exclusively owns `lo_i..hi_i` in `plans`.
                    unsafe { slot_ptr.write(i, Some(CallPlan::Include(r))) };
                } else if !builtins::is_item(id) {
                    let mut p = BuiltinPlan::new(bases[i]);
                    let r = builtins::plan_builtin(self, m, id, &call, &mut p);
                    // SAFETY: block `b` exclusively owns `lo_i..hi_i` in `plans`.
                    unsafe { slot_ptr.write(i, Some(CallPlan::Builtin(p, r))) };
                }
            }
        });
        // Batch-lex all successfully pre-read `include!()` files in one `CpuLexer` call (1 pool job + 1 `Regions`
        // mapping instead of one per file), interning symbols on demand in exact commit/token order below.
        let mut inc_bytes: Vec<u8> = Vec::new();
        let mut inc_fs: Vec<u32> = vec![0u32];
        let mut inc_slots: Vec<Option<usize>> = vec![None; calls.len()];
        let mut total_inc_bytes = 0usize;
        for (i, plan) in plans.iter().enumerate() {
            if let Some(CallPlan::Include(Ok((_, bytes)))) = plan {
                inc_slots[i] = Some(inc_fs.len() - 1);
                total_inc_bytes += bytes.len();
                inc_fs.push(total_inc_bytes as u32);
            }
        }
        let mut inc_lex: Option<Result<(concorde_lex::cpu::CpuLexOutput, Vec<u32>), String>> = if inc_fs.len() > 1 {
            inc_bytes.reserve(total_inc_bytes);
            for plan in &plans {
                if let Some(CallPlan::Include(Ok((_, bytes)))) = plan {
                    inc_bytes.extend_from_slice(bytes);
                }
            }
            let mut limits = concorde_lex::LexLimits::for_source(inc_bytes.len());
            limits.token_capacity = (inc_bytes.len() / 2).max(4096);
            let lex_res = if inc_bytes.len() >= (64 << 10) && self.pool.threads() > 1 {
                concorde_lex::cpu::CpuLexer::lex_blocking_on(self.pool, &inc_bytes, &inc_fs, limits)
            } else {
                self.lexer_for(inc_bytes.len()).lex_blocking_with(&inc_bytes, &inc_fs, limits)
            };
            Some(lex_res.map(|out| {
                let first_dyn = concorde_lex::sym::FIRST_DYNAMIC as usize;
                let mut sym_map = vec![NONE; out.symbol_count().max(first_dyn)];
                for (id, slot) in sym_map.iter_mut().enumerate().take(first_dyn) {
                    *slot = id as u32;
                }
                (out, sym_map)
            }))
        } else {
            None
        };
        let mut placed: Vec<(usize, Placed)> = Vec::with_capacity(calls.len());
        let mut end = self.toks.len();
        for (i, (&(node, m, call), plan)) in calls.iter().zip(plans).enumerate() {
            let start = end;
            let r = match plan {
                Some(CallPlan::Builtin(p, r)) if !eager(&r) => {
                    self.commit_builtin_plan(p, r, start, &mut end, &mut placed)
                }
                Some(CallPlan::Include(Ok((path, bytes)))) => {
                    self.flush(&mut placed, end);
                    let slot_idx = inc_slots[i].expect("include slot");
                    let r = match inc_lex.as_mut() {
                        Some(Ok((out, sym_map))) => {
                            let base = self.src.base.len() as u32;
                            let shift = base.wrapping_sub(inc_fs[slot_idx]);
                            self.src.base.extend_from_slice(&bytes);
                            self.files.push(super::FileMeta { path, start: base });
                            let t0 = out.file_token_start[slot_idx] as usize;
                            let t1 = out.file_token_start[slot_idx + 1] as usize;
                            let n = t1 - t0;
                            let first = self.toks.len();
                            let okind = &out.kind()[t0..t1];
                            let oflags = &out.flags()[t0..t1];
                            let olo = &out.lo()[t0..t1];
                            let ohi = &out.hi()[t0..t1];
                            let oaux = &out.aux()[t0..t1];
                            let (sym_lo, sym_hi) = (out.sym_lo(), out.sym_hi());
                            let edition = {
                                let cr = if call.node == NONE { 0 } else { self.crate_of(call.node) as usize };
                                self.crates[cr].edition
                            };
                            let t = &mut self.toks;
                            t.kind.extend_from_slice(okind);
                            t.flags.extend_from_slice(oflags);
                            t.lo.extend(olo.iter().map(|&x| x.wrapping_add(shift)));
                            t.hi.extend(ohi.iter().map(|&x| x.wrapping_add(shift)));
                            t.aux.reserve(n);
                            for (&k, &a) in okind.iter().zip(oaux) {
                                let mapped = if k == kind::IDENT
                                    || k == kind::LIFETIME
                                    || (kind::is_lit(k) && a != NO_SYM)
                                {
                                    let id = a as usize;
                                    let mut g = sym_map[id];
                                    if g == NONE {
                                        let text = &inc_bytes[sym_lo[id] as usize..sym_hi[id] as usize];
                                        g = self.syms.intern(&mut self.src, text);
                                        sym_map[id] = g;
                                    }
                                    g
                                } else {
                                    a
                                };
                                t.aux.push(mapped);
                            }
                            t.ctx.resize(first + n, 0);
                            concorde_lex::mark_edition(
                                &t.kind[first..first + n],
                                &mut t.flags[first..first + n],
                                &t.aux[first..first + n],
                                edition,
                            );
                            Ok(0)
                        }
                        Some(Err(msg)) => Err(msg.clone()),
                        None => unreachable!(),
                    };
                    end = self.toks.len();
                    r
                }
                Some(CallPlan::Include(Err(msg))) => Err(msg),
                _ => {
                    // Not planned (the item-position builtins) or planned for another context base: in place.
                    self.flush(&mut placed, end);
                    let r = self.expand_call(m, &call, None, true);
                    end = self.toks.len();
                    r
                }
            };
            match r {
                Ok(arm) => {
                    // What `out_of` records for a builtin (it leaves `last` at its default).
                    outs.push(Out::new(start as u32, end as u32, node, m, arm, 0, (0, 0)));
                    st.invocations += 1;
                }
                Err(msg) => {
                    if self.toks.len() > start {
                        self.truncate_toks(start);
                    }
                    end = start;
                    self.diags.push(Diag { node, msg });
                    st.failed += 1;
                }
            }
        }
        self.flush(&mut placed, end);
        if let Some(Ok((out, _))) = inc_lex
            && out.token_count() >= 16_384
        {
            self.push_bg_drop(std::thread::spawn(move || drop((out, inc_bytes))));
        }
    }

    /// Applies a pre-planned builtin's side effects and queues its tokens at `start` (or drops them on error).
    fn commit_builtin_plan(
        &mut self,
        mut p: BuiltinPlan,
        r: Result<(), String>,
        start: usize,
        end: &mut usize,
        placed: &mut Vec<(usize, Placed)>,
    ) -> Result<u32, String> {
        let old_base = p.base;
        let new_base = if p.begin.is_some() {
            let nb = self.hyg.ctx.len() as u32;
            p.base = nb;
            nb
        } else {
            old_base
        };
        let res = self.apply_effects(&mut p);
        r.map(|()| {
            *end += p.n_tok as usize;
            placed.push((start, Placed::Builtin(p, res, old_base, new_base)));
            0
        })
    }

    /// Writes the outputs `placed` (each at its first token; together the buffer's tokens up to `end`) in parallel,
    /// and empties it.
    pub(super) fn flush(&mut self, placed: &mut Vec<(usize, Placed)>, end: usize) {
        if placed.is_empty() {
            return;
        }
        let base = self.toks.len();
        debug_assert_eq!(placed[0].0, base, "outputs placed from the buffer's end");
        let pool = self.pool;
        let (src, cols) = Cols::spare_with_src(&mut self.toks, end - base);
        let list = &*placed;
        // Waking the pool costs tens of microseconds: small rounds are written here.
        const FLUSH_BLOCK: usize = 16;
        let n_blocks = list.len().div_ceil(FLUSH_BLOCK);
        let weight = if end - base >= FLUSH_PAR_TOKENS { list.len() } else { 0 };
        Self::par_each_on(pool, n_blocks, weight, |blk| {
            let lo_j = blk * FLUSH_BLOCK;
            let hi_j = (lo_j + FLUSH_BLOCK).min(list.len());
            for (at, w) in &list[lo_j..hi_j] {
                // SAFETY: each output owns `at..` its size of the spare range (the places come from a running sum of
                // the sizes, ending at `end`); `src` reads only `0..base` from the same raw-pointer provenance.
                unsafe {
                    match w {
                        Placed::Rules(plan, old_base, new_base) => {
                            write_plan_raw_rebased(&plan.ops, src, &cols, at - base, *old_base, *new_base);
                        }
                        Placed::Builtin(p, res, old_base, new_base) => {
                            p.write_raw_rebased(res, src, &cols, at - base, *old_base, *new_base);
                        }
                    }
                }
            }
        });
        // SAFETY: every token of `base..end` was written by exactly one output.
        unsafe { self.toks.set_len(end) };
        if placed.len() >= 2048 {
            let old = std::mem::take(placed);
            self.push_bg_drop(std::thread::spawn(move || drop(old)));
        } else {
            placed.clear();
        }
    }

    pub(super) fn call_of_node(&self, node: u32) -> Option<Call> {
        let a = &self.arena;
        let (mut seg, mut delim) = (None, None);
        for c in a.children(node as usize) {
            let kd = a.kind(c);
            if kd == k::DELIM {
                delim = Some(c);
            } else if seg.is_none() && kd == k::PATH_SEG {
                seg = Some(c);
            }
        }
        let (delim, seg) = (delim?, seg?);
        Some(Call { node, args: (a.tok_lo[delim] as usize + 1, a.tok_hi[delim] as usize - 1), path_tok: a.tok_lo[seg] })
    }
}
