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

use super::chain::CallSegs;
use super::jobs::SyncSlotPtr;
use super::outs::Out;
use super::*;
use crate::builtins::{self, BuiltinPlan, Call};
use crate::expand::{ExpandCaps, ExpandScratch, plan_rules_in_with, with_worker_scratch};
use crate::isa::{P_COPY_ARG, P_COPY_DEF, P_EMIT};
use crate::parse::FragParser;
use crate::plan::{Cols, PlanOp, SrcCols, write_plan_raw_in, write_plan_raw_rebased};
use concorde_lex::sym::{
    KW_AS, KW_CONST, KW_ENUM, KW_EXTERN, KW_FN, KW_IMPL, KW_LET, KW_MACRO, KW_MOD, KW_PUB, KW_STATIC, KW_STRUCT,
    KW_TRAIT, KW_TYPE, KW_USE, MACRO_RULES,
};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Calls planned in one pass: runs entire `rustc-main` body rounds (~39k calls) in a single parallel batch without
/// splitting into multiple plan/commit/flush cycles while keeping transient per-worker op arenas bounded.
const PLAN_CHUNK: usize = 1 << 16;

/// Provisional hygiene context tag for token-space chained body macro expansions (remapped to real `hyg.ctx` IDs in
/// `commit`/`flush_with`). Disjoint from real contexts (`< 2^31`).
const BODY_PROV: u32 = 1 << 31;
/// Maximum nested token-space chain depth per root body call before leaving remaining calls for the next round.
const MAX_BODY_CHAIN_DEPTH: u16 = 512;
/// Maximum total chained sub-expansions per root body call.
const MAX_BODY_CHAIN_STEPS: usize = 2048;
/// Maximum total output tokens accumulated for one chained root body call before bailing out to normal rounds.
const MAX_BODY_CHAIN_TOKS: usize = 65_536;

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

/// The plan of one call in `builtins_planned`.
enum CallPlan {
    /// A builtin's plan, and whether it failed (its effects up to the failure are applied all the same).
    Builtin(Box<BuiltinPlan>, Result<(), String>),
    /// A pre-read `include!()` file (lexed together in one `CpuLexer` batch by `builtins_planned`).
    Include(Result<(std::path::PathBuf, Vec<u8>), String>),
}

/// Compact handle into a worker's flat `Vec<PlanOp>` arena (zero per-call heap allocation or drop).
#[derive(Clone, Copy)]
struct RuleSlice {
    wid: u16,
    op_lo: u32,
    op_hi: u32,
    n_tok: u32,
    arm: u32,
}

/// One hygiene-allocation step of a token-space chained body macro expansion.
#[derive(Clone, Copy)]
struct ChainStep {
    m: u32,
    call_tok: u32,
    call_ctx: u32,
}

/// Compact handle into a worker's flat `Toks` + `ChainStep` arenas for a multi-step chained body macro expansion.
#[derive(Clone, Copy)]
struct ChainSlice {
    wid: u16,
    tok_lo: u32,
    tok_hi: u32,
    step_lo: u32,
    step_hi: u32,
    arm: u32,
}

/// Per-worker reusable arenas for `plan_body_calls` (zero per-call heap allocations across body rounds).
#[derive(Default)]
pub(crate) struct WorkerArena {
    ops: Vec<PlanOp>,
    toks: Toks,
    steps: Vec<ChainStep>,
    /// Flat quoted-literal bytes for zero-alloc `SinglePlan::ExtLit` (`stringify!`, `concat!`, `env!`).
    lit_bytes: Vec<u8>,
    /// Reusable token-space chaining scratch kept warm across rounds.
    chain: ChainScratch,
}

impl WorkerArena {
    fn clear(&mut self) {
        self.ops.clear();
        self.toks.clear();
        self.steps.clear();
        self.lit_bytes.clear();
    }
}

/// Zero-allocation single-token builtin plan for `cfg!()`, `line!()`, `column!()`, `file!()`, `module_path!()`,
/// `stringify!()`, `concat!()`, and `env!()`.
#[derive(Clone, Copy)]
enum SinglePlan {
    Bool(bool),
    Int(u32),
    File(u32),
    ModPath(u32),
    /// Quoted string literal bytes stored in `worker_arenas[wid].lit_bytes[lo..hi]`.
    ExtLit(u16, u32, u32),
}

/// Direct per-call plan output for `plan_body_calls` (written straight into call-indexed slots by workers).
#[derive(Default)]
enum BodyPlan {
    #[default]
    None,
    Rules(RuleSlice),
    Chained(ChainSlice),
    SingleTok(SinglePlan),
    DirectFormat(crate::builtins::format::FormatArgs),
    Builtin(Box<BuiltinPlan>, Result<(), String>),
}

/// An output placed at the end of the token buffer, to be written by `flush_with`: its first token and what it is (a
/// slice into `worker_arenas`, a chained token slice with provisional contexts remapped via `real_ctxs`, a single
/// synthesized token, a boxed builtin plan referencing `builtin_res[rlo..rhi]`, or a pre-staged proc-macro output).
pub(super) enum Placed {
    RulesSlice(u16, u32, u32, u32, u32),
    Chained(u16, u32, u32, u32),
    Single(u8, u32, u32, u32, u32),
    Builtin(Box<BuiltinPlan>, u32, u32, u32, u32),
    StagedPm(Box<Toks>, u32, u32, bool),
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
    fn found(
        &self,
        node: u32,
        memo: &mut super::scope::ResolveCtxMemo<'_>,
        body_held: &crate::procmacro::HeldItems,
    ) -> Found {
        if self.dead[node as usize] != 0 || self.exp_of.contains_key(&node) {
            return Found::Skip;
        }
        // Proc macros: an attribute macro on a statement or expression goes first, and nothing inside it before it.
        // While the invocations are held (`pm_hold`: the host is not up yet) they wait in the queue.
        let held = self.pm.as_ref().is_some_and(|p| p.hold);
        if !body_held.is_empty() {
            if body_held.contains(node) {
                if held {
                    return Found::Later;
                }
                if let Some((attr, m, args, entry)) = self.pm_body_attr(node as usize) {
                    let call = Call { node, args, path_tok: args.0 as u32 };
                    return Found::Call(BodyCall { node, m, call, entry, attr, has_docs: false });
                }
            }
            let p = self.arena.parent[node as usize];
            if p != NONE && body_held.contains_ancestor(&self.arena, p) {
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
                // Check enclosing statement using the shared front/checker `Arena::statement_macro` rule.
                let a = &self.arena;
                let mut p = a.parent[node as usize];
                while p != NONE && a.invisible_expr(p as usize) {
                    p = a.parent[p as usize];
                }
                if p != NONE && a.statement_macro(p as usize) == Some(node as usize) {
                    crate::parse::ENTRY_STMTS
                } else {
                    crate::parse::ENTRY_EXPR
                }
            }
        };
        let builtin = self.macros[m as usize].builtin;
        if held && builtin != 0 && builtins::has_held_pm_arg(self, builtin, &call) {
            return Found::Later;
        }
        if builtin == builtins::BI_ASM && builtins::asm::has_unresolved_template_macro(self, &call, memo) {
            return Found::Later;
        }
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
        max_rounds: usize,
    ) -> Result<(), String> {
        let mut nodes = nodes;
        if let Some(pm) = self.pm.as_mut()
            && !pm.body_targets.is_empty()
        {
            // Prune dead/already-expanded targets so subsequent body rounds skip ancestor walks once all body attrs finish.
            let dead = &self.dead;
            let exp_of = &self.exp_of;
            pm.body_targets.retain(|&n| dead[n as usize] == 0 && !exp_of.contains_key(&n));
            if !pm.body_targets.is_empty() {
                // A macro statement an attribute macro stands on is queued twice (as a call and as the attribute's target).
                let mut seen = concorde_cpu::FxSet::default();
                nodes.retain(|&n| seen.insert(n));
            }
        }
        let span = concorde_cpu::trace::span("bodies: resolve macro calls");
        {
            let _ps = concorde_cpu::trace::span("bodies: prescan_uses");
            self.prescan_uses();
        }
        let body_held = self
            .pm
            .as_ref()
            .filter(|p| !p.body_targets.is_empty())
            .map_or_else(Default::default, |p| crate::procmacro::HeldItems::from_set(&p.body_targets));
        let mut calls: Vec<BodyCall> = vec![];
        let found: Vec<Found> = self.with_renames_read(|ren| {
            if nodes.len() < 4 * RESOLVE_BLOCK {
                let mut memo = super::scope::ResolveCtxMemo::with_renames(ren);
                nodes.iter().map(|&node| self.found(node, &mut memo, &body_held)).collect()
            } else {
                // Resolved on the pool into disjoint slots (zero mutexes), then taken in node order.
                let n_blocks = nodes.len().div_ceil(RESOLVE_BLOCK);
                self.par_map_blocks_with(
                    nodes.len(),
                    RESOLVE_BLOCK,
                    n_blocks * PAR_PER_BLOCK,
                    || super::scope::ResolveCtxMemo::with_renames(ren),
                    |memo, idx| self.found(nodes[idx], memo, &body_held),
                )
            }
        });
        for (node, f) in nodes.into_iter().zip(found) {
            match f {
                Found::Skip => {}
                Found::Later => self.body_pending.push(node),
                Found::Call(c) => calls.push(c),
            }
        }
        // Only ready calls consume rounds; unresolved or host-pending calls remain queued without triggering a false
        // recursion-limit error when another expansion used the last round.
        if calls.is_empty() {
            return Ok(());
        }
        if st.rounds >= max_rounds {
            let c = &calls[0];
            let name = String::from_utf8_lossy(self.syms.text(&self.src, self.macros[c.m as usize].name));
            let at = self
                .locate(self.arena.tok_lo[c.node as usize] as usize)
                .map_or(String::new(), |(path, line, col)| format!(" at {}:{line}:{col}", path.display()));
            return Err(format!("recursion limit reached while expanding `{name}!` ({max_rounds} rounds){at}"));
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
        // Zero-parse direct `E_LIT` outputs for single-token `ENTRY_EXPR` builtins (`file!`/`line!`/`column!`/`module_path!`/`cfg!`):
        // `(node, macro_id, tok_kind, tok_lo, tok_hi, tok_aux, tok_ctx)` — bypasses `syn.parse_fragments`, `append_parsed_roots`, and `kill_scan`.
        let mut direct_lits: Vec<(u32, u32, u8, u32, u32, u32, u32)> = Vec::new();
        // Zero-parse direct `E_FORMAT_ARGS` outputs for zero-argument `ENTRY_EXPR` `format_args!` family calls.
        let mut direct_fmts: Vec<(u32, u32, crate::builtins::format::FormatArgs)> = Vec::new();
        self.hyg.expn.reserve(calls.len());
        self.hyg.ctx.reserve(calls.len() * 4);
        // Pre-batch all body proc-macro calls across all hosts in one parallel `expand_many` call instead of
        // running them one-by-one serially inside the commit loop.
        let mut pm_pre: concorde_cpu::FxMap<
            usize,
            (
                crate::procmacro::PmDecl,
                Result<crate::procmacro::PmOut, String>,
                Option<Result<crate::procmacro::StagedPmOut, String>>,
            ),
        > = Default::default();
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
                let entries = self.pm_run_body_batch(&pm_batch);
                for (idx, entry) in pm_idxs.into_iter().zip(entries) {
                    if let Some(v) = entry {
                        pm_pre.insert(idx, v);
                    }
                }
            }
        }
        if !calls.is_empty() {
            // Builtins look symbols up while they are planned; prepare lazy location caches if any `line!`/`file!`
            // calls appear in this round so every `line!`/`file!` call is O(1) across all workers.
            self.syms.prepare(&self.src);
            let (mut n_line, mut n_file) = (0usize, 0usize);
            for c in &calls {
                match self.macros[c.m as usize].builtin {
                    builtins::BI_LINE => n_line += 1,
                    builtins::BI_FILE => n_file += 1,
                    _ => {}
                }
            }
            if n_file > 0 {
                self.sync_file_root_cache();
            }
            if n_line >= 64 {
                self.ensure_line_blocks(None);
            } else if n_line > 0 {
                let mut line_files: Vec<u32> = Vec::with_capacity(n_line);
                for c in &calls {
                    if self.macros[c.m as usize].builtin == builtins::BI_LINE
                        && let Some((f, _)) = self.locate_call_file_and_lo(&c.call)
                    {
                        line_files.push(f as u32);
                    }
                }
                self.ensure_line_blocks(Some(&line_files));
            }
            let kw_true = self.syms.peek(&self.src, b"true");
            let kw_false = self.syms.peek(&self.src, b"false");
            let total_arg_toks: usize = calls.iter().map(|c| c.call.args.1.saturating_sub(c.call.args.0)).sum();
            let n_workers =
                if calls.len() >= 16 || total_arg_toks >= 256 { self.pool.threads().max(1) } else { 1 };
            let mut worker_arenas = std::mem::take(&mut self.body_worker_arenas);
            if worker_arenas.len() < n_workers {
                worker_arenas.resize_with(n_workers, WorkerArena::default);
            }
            let mut real_ctxs: Vec<u32> = Vec::new();
            let mut builtin_res: Vec<(u32, u32)> = Vec::new();
            let mut k = 0;
            // Each pass plans up to `PLAN_CHUNK` calls from `k` on and commits all of them in order. When an earlier call
            // shifts `hyg.ctx.len()` (e.g. an eager `concat!(m!(), ..)` or proc macro), subsequent pre-planned calls
            // rebase their synthesized context base in parallel during `flush_with` instead of mutating plans serially.
            while k < calls.len() {
                for a in &mut worker_arenas[..n_workers] {
                    a.clear();
                }
                real_ctxs.clear();
                builtin_res.clear();
                let t = std::time::Instant::now();
                let span = concorde_cpu::trace::span_with(|| format!("bodies: plan macro calls ({})", calls.len() - k));
                let (mut plans, bases) = self.plan_body_calls(
                    &calls[k..calls.len().min(k + PLAN_CHUNK)],
                    k,
                    &pm_pre,
                    &mut worker_arenas[..n_workers],
                );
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
                        // A pre-staged body proc macro queues into `Placed::StagedPm` without mid-loop flushes.
                        if let Some((decl, out, staged)) = pm_pre.remove(&global_i) {
                            match self.pm_prepare_body_batched(c.node, c.attr, &decl, out, staged) {
                                Ok(crate::procmacro::PreparedBodyPm::Staged(toks, local_base, shift, has_local)) => {
                                    let n = toks.len();
                                    if n > 0 {
                                        end += n;
                                        placed.push((
                                            start,
                                            Placed::StagedPm(Box::new(toks), local_base, shift, has_local),
                                        ));
                                    }
                                    Ok(0)
                                }
                                Ok(crate::procmacro::PreparedBodyPm::Raw(toks)) => {
                                    if toks.is_empty() {
                                        Ok(0)
                                    } else {
                                        self.flush_with(
                                            &mut placed,
                                            end,
                                            &worker_arenas,
                                            &real_ctxs,
                                            &mut builtin_res,
                                        );
                                        let r = self.pm_append(&toks, self.crate_of(c.node)).map(|_| 0);
                                        end = self.toks.len();
                                        r
                                    }
                                }
                                Err(e) => Err(e),
                            }
                        } else {
                            self.flush_with(&mut placed, end, &worker_arenas, &real_ctxs, &mut builtin_res);
                            let r = match c.attr {
                                NONE => self.pm_bang(c.node, c.m, &c.call).map(|_| 0),
                                attr => self.pm_body_attr_run(c.node, c.m, attr, c.call.args).map(|_| 0),
                            };
                            end = self.toks.len();
                            r
                        }
                    } else if self.macros[c.m as usize].builtin != 0 {
                        match std::mem::take(&mut plans[i]) {
                            BodyPlan::SingleTok(sp) => {
                                let (kd, tlo, thi, aux, ctx) = match sp {
                                    SinglePlan::Bool(v) => {
                                        let pt = c.call.path_tok as usize;
                                        let call_ctx = self.toks.ctx[pt];
                                        let (_, new_base) = self.hyg.begin(
                                            c.m,
                                            crate::hygiene::TRANSP_SEMI,
                                            &[0],
                                            c.call.path_tok,
                                            call_ctx,
                                        );
                                        let sym = if v {
                                            kw_true.unwrap_or_else(|| self.syms.intern(&mut self.src, b"true"))
                                        } else {
                                            kw_false.unwrap_or_else(|| self.syms.intern(&mut self.src, b"false"))
                                        };
                                        (kind::IDENT, self.toks.lo[pt], self.toks.hi[pt], sym, new_base)
                                    }
                                    SinglePlan::Int(n) => {
                                        let (lo, hi) = self.intern_int_lit_span(n);
                                        (kind::LIT_INT, lo, hi, NO_SYM, 0)
                                    }
                                    SinglePlan::File(f) => {
                                        let (lo, hi) = self.intern_file_lit_span(f as usize);
                                        (kind::LIT_STR, lo, hi, NO_SYM, 0)
                                    }
                                    SinglePlan::ModPath(mk) => {
                                        let (lo, hi) = self.intern_mod_lit_span(mk);
                                        (kind::LIT_STR, lo, hi, NO_SYM, 0)
                                    }
                                    SinglePlan::ExtLit(wid, blo, bhi) => {
                                        let bytes = &worker_arenas[wid as usize].lit_bytes[blo as usize..bhi as usize];
                                        let (lo, hi) = self.src.add(bytes);
                                        (kind::LIT_STR, lo, hi, NO_SYM, 0)
                                    }
                                };
                                if c.entry == crate::parse::ENTRY_EXPR {
                                    direct_lits.push((c.node, c.m, kd, tlo, thi, aux, ctx));
                                    st.invocations += 1;
                                    continue;
                                }
                                end += 1;
                                placed.push((start, Placed::Single(kd, tlo, thi, aux, ctx)));
                                Ok(0)
                            }
                            BodyPlan::DirectFormat(fmt) => {
                                direct_fmts.push((c.node, c.m, fmt));
                                st.invocations += 1;
                                continue;
                            }
                            BodyPlan::Builtin(p, r) if !eager(&r) => {
                                self.commit_builtin_plan(p, r, start, &mut end, &mut placed, &mut builtin_res)
                            }
                            _ => self.expand_in_place_with(
                                c.m,
                                &c.call,
                                None,
                                false,
                                &mut placed,
                                &mut end,
                                &worker_arenas,
                                &real_ctxs,
                                &mut builtin_res,
                            ),
                        }
                    } else {
                        match std::mem::take(&mut plans[i]) {
                            BodyPlan::Rules(sl) => {
                                let base = self.begin_rules(c.m, &c.call);
                                end += sl.n_tok as usize;
                                placed.push((start, Placed::RulesSlice(sl.wid, sl.op_lo, sl.op_hi, bases[i], base)));
                                Ok(sl.arm)
                            }
                            BodyPlan::Chained(ch) => {
                                let rlo = real_ctxs.len() as u32;
                                let steps = &worker_arenas[ch.wid as usize].steps[ch.step_lo as usize..ch.step_hi as usize];
                                for step in steps {
                                    let call_ctx = if step.call_ctx & BODY_PROV != 0 {
                                        real_ctxs[rlo as usize + (step.call_ctx & !BODY_PROV) as usize]
                                    } else {
                                        step.call_ctx
                                    };
                                    let opaque = self.prog.macros[step.m as usize][2] & crate::program::MF_OPAQUE != 0;
                                    let classes = self.prog.macro_classes(step.m);
                                    let transp = if opaque {
                                        crate::hygiene::TRANSP_OPAQUE
                                    } else {
                                        crate::hygiene::TRANSP_SEMI
                                    };
                                    let (_, rb) = self.hyg.begin(step.m, transp, classes, step.call_tok, call_ctx);
                                    for off in 0..classes.len() as u32 {
                                        real_ctxs.push(rb + off);
                                    }
                                }
                                let n_tok = (ch.tok_hi - ch.tok_lo) as usize;
                                if n_tok > 0 {
                                    end += n_tok;
                                    placed.push((start, Placed::Chained(ch.wid, ch.tok_lo, ch.tok_hi, rlo)));
                                }
                                st.invocations += steps.len().saturating_sub(1);
                                Ok(ch.arm)
                            }
                            _ => {
                                let base = self.begin_rules(c.m, &c.call);
                                st.serial_rules += 1;
                                self.expand_in_place_with(
                                    c.m,
                                    &c.call,
                                    Some(base),
                                    false,
                                    &mut placed,
                                    &mut end,
                                    &worker_arenas,
                                    &real_ctxs,
                                    &mut builtin_res,
                                )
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
                            self.fail_call(c.node, start, msg, &mut st.failed);
                            end = start;
                        }
                    }
                }
                drop(span);
                let span = concorde_cpu::trace::span("bodies: write macro outputs");
                self.flush_with(&mut placed, end, &worker_arenas, &real_ctxs, &mut builtin_res);
                drop(span);
                st.builtin_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            self.body_worker_arenas = worker_arenas;
        }
        if jobs.is_empty() && direct_lits.is_empty() && direct_fmts.is_empty() {
            return Ok(());
        }
        if !jobs.is_empty() {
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
                self.syntax_errors.push(SyntaxError {
                    token: e.token + lo as u32,
                    call: node,
                    message: e.message.clone(),
                });
                self.diags.push(Diag {
                    node,
                    msg: format!("parse error in expansion: {} (token {})", e.message, e.token + lo as u32),
                });
            }
            let (base, roots) = self.append_parsed_roots(parsed.arena.seg(), lo as u32, NONE);
            let crate::parse::Parsed { arena: parsed_arena, errors: parsed_errors } = parsed;
            if parsed_arena.len() >= super::round::DROP_BESIDE_NODES && !concorde_cpu::is_beside() {
                self.push_bg_drop(std::thread::spawn(move || drop(parsed_arena)));
            } else {
                drop(parsed_arena);
            }
            drop(parsed_errors);
            let first_exp = self.expansions.len();
            self.exp_of.reserve(jobs.len());
            self.expansions.reserve(jobs.len());
            for &(node, m, arm, _) in &jobs {
                let idx = self.expansions.len() as u32;
                self.expansions.push(Exp { node, macro_id: m, lo: 0, hi: 0, root: NONE, arm, ctx_base: 0, args: (0, 0) });
                self.insert_exp_of(node, idx);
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
        }
        if !direct_lits.is_empty() {
            let t = std::time::Instant::now();
            let _span = concorde_cpu::trace::span("bodies: link direct literals");
            let n = direct_lits.len();
            let lit_base = self.arena.len();
            self.toks.kind.reserve(n);
            self.toks.flags.reserve(n);
            self.toks.lo.reserve(n);
            self.toks.hi.reserve(n);
            self.toks.aux.reserve(n);
            self.toks.ctx.reserve(n);
            self.arena.head.reserve(n);
            self.arena.parent.reserve(n);
            self.arena.size.reserve(n);
            self.arena.tok_lo.reserve(n);
            self.arena.tok_hi.reserve(n);
            self.arena.payload.reserve(n);
            self.expansions.reserve(n);
            self.exp_of.reserve(n);
            for (node, m, kd, tlo, thi, aux, ctx) in direct_lits {
                let tid = self.toks.len() as u32;
                self.toks.kind.push(kd);
                self.toks.flags.push(0);
                self.toks.lo.push(tlo);
                self.toks.hi.push(thi);
                self.toks.aux.push(aux);
                self.toks.ctx.push(ctx);
                let nid = self.arena.len() as u32;
                self.arena.head.push(k::E_LIT as u32);
                self.arena.parent.push(node);
                self.arena.size.push(1);
                self.arena.tok_lo.push(tid);
                self.arena.tok_hi.push(tid + 1);
                self.arena.payload.push(tid);
                let idx = self.expansions.len() as u32;
                self.expansions.push(Exp { node, macro_id: m, lo: 0, hi: 0, root: nid, arm: 0, ctx_base: 0, args: (0, 0) });
                self.insert_exp_of(node, idx);
            }
            self.dead.resize(self.arena.len(), 0);
            self.record_scanned_uses(lit_base, self.arena.len(), Vec::new());
            st.link_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        if !direct_fmts.is_empty() {
            let t = std::time::Instant::now();
            let _span = concorde_cpu::trace::span("bodies: link direct format_args");
            let n = direct_fmts.len();
            let fmt_base = self.arena.len();
            self.formats.reserve(n);
            self.arena.head.reserve(n);
            self.arena.parent.reserve(n);
            self.arena.size.reserve(n);
            self.arena.tok_lo.reserve(n);
            self.arena.tok_hi.reserve(n);
            self.arena.payload.reserve(n);
            self.expansions.reserve(n);
            self.exp_of.reserve(n);
            for (node, m, fmt) in direct_fmts {
                let fid = self.formats.len() as u32;
                self.formats.push(fmt);
                let nid = self.arena.len() as u32;
                let tlo = self.arena.tok_lo[node as usize];
                let thi = self.arena.tok_hi[node as usize];
                self.arena.head.push(k::E_FORMAT_ARGS as u32);
                self.arena.parent.push(node);
                self.arena.size.push(1);
                self.arena.tok_lo.push(tlo);
                self.arena.tok_hi.push(thi);
                self.arena.payload.push(fid);
                let idx = self.expansions.len() as u32;
                self.expansions.push(Exp { node, macro_id: m, lo: 0, hi: 0, root: nid, arm: 0, ctx_base: 0, args: (0, 0) });
                self.insert_exp_of(node, idx);
            }
            self.dead.resize(self.arena.len(), 0);
            self.record_scanned_uses(fmt_base, self.arena.len(), Vec::new());
            st.link_ms += t.elapsed().as_secs_f64() * 1e3;
        }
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
                if len > 0 && *dst != src_lo {
                    t.copy_within(src_lo..src_hi, *dst);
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

    /// Plans `calls` directly into call-indexed `BodyPlan` slots on the pool, storing all `macro_rules!` `PlanOp`s
    /// (and token-space chained outputs for pure-macro expansions like `quote!`, `debug!`, `assert_eq!`) in per-worker
    /// flat arenas (`worker_arenas`) to eliminate per-call heap allocations and intermediate AST parse rounds.
    fn plan_body_calls(
        &self,
        calls: &[BodyCall],
        from: usize,
        pm_pre: &concorde_cpu::FxMap<
            usize,
            (
                crate::procmacro::PmDecl,
                Result<crate::procmacro::PmOut, String>,
                Option<Result<crate::procmacro::StagedPmOut, String>>,
            ),
        >,
        worker_arenas: &mut [WorkerArena],
    ) -> (Vec<BodyPlan>, Vec<u32>) {
        let mut next = self.hyg.ctx.len() as u32;
        let mut bases = Vec::with_capacity(calls.len());
        let mut rule_idxs: Vec<u32> = Vec::new();
        let mut built: Vec<u32> = Vec::new();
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
                    built.push(i as u32);
                }
                // `SinglePlan::{Int, File, ModPath, ExtLit}` emit `ctx = 0` without calling `hyg.begin`, so reserve 0
                // here to keep subsequent pre-planned `bases[i]` aligned with `self.hyg.ctx.len()` (zero rebase).
                if !matches!(
                    info.builtin,
                    builtins::BI_LINE
                        | builtins::BI_COLUMN
                        | builtins::BI_FILE
                        | builtins::BI_MODULE_PATH
                        | builtins::BI_STRINGIFY
                        | builtins::BI_CONCAT
                        | builtins::BI_ENV
                ) {
                    next += builtin_ctxs(info.builtin);
                }
                continue;
            }
            rule_idxs.push(i as u32);
            next += self.prog.macro_classes(c.m).len() as u32;
        }
        // Largest arguments first so long `macro_rules!` / `quote!` TT-munchers never straggle at the tail.
        let mut total_rule_arg_toks = 0usize;
        for &i in &rule_idxs {
            let a = calls[i as usize].call.args;
            total_rule_arg_toks += a.1.saturating_sub(a.0);
        }
        if rule_idxs.len() >= 8 {
            rule_idxs.sort_unstable_by_key(|&i| {
                let a = calls[i as usize].call.args;
                std::cmp::Reverse(a.1 - a.0)
            });
        }
        let mut plans: Vec<BodyPlan> = (0..calls.len()).map(|_| BodyPlan::None).collect();
        let plan_ptr = SyncSlotPtr::new(plans.as_mut_ptr());
        let arena_ptr = SyncSlotPtr::new(worker_arenas.as_mut_ptr());
        let n_rules = rule_idxs.len();
        let n_built = built.len();
        const SINGLE_HEAD: usize = 256;
        const TAIL_CHUNK: usize = 8;
        const BUILT_BLOCK: usize = 8;
        let n_built_blocks = n_built.div_ceil(BUILT_BLOCK);
        let rule_next = AtomicUsize::new(0);
        let built_next = AtomicUsize::new(0);
        let (prog, toks, src) = (&self.prog, &self.toks, &self.src);
        let bases_ref = &bases[..];
        let rule_idxs_ref = &rule_idxs[..];
        let built_ref = &built[..];
        self.with_renames_read(|ren| {
            let work = |wid: usize| {
                // SAFETY: `Pool::run_claimed` gives each active worker a unique `wid` in `0..worker_arenas.len()`.
                let arena = unsafe { arena_ptr.get_mut(wid) };
                let mut memo = super::scope::ResolveCtxMemo::with_renames(ren);
                with_worker_scratch(|scr| {
                    loop {
                        let cur = rule_next.load(Ordering::Relaxed);
                        if cur >= n_rules {
                            break;
                        }
                        let step = if cur < SINGLE_HEAD { 1 } else { TAIL_CHUNK };
                        let k0 = rule_next.fetch_add(step, Ordering::Relaxed);
                        if k0 >= n_rules {
                            break;
                        }
                        let k1 = (k0 + step).min(n_rules);
                        for &idx in &rule_idxs_ref[k0..k1] {
                            let i = idx as usize;
                            let c = &calls[i];
                            let caps = ExpandCaps::default();
                            let transparent = prog.macros[c.m as usize][2] & crate::program::MF_TRANSPARENT != 0;
                            if let Ok(arm) = plan_rules_in_with(
                                prog,
                                c.m,
                                toks,
                                toks,
                                src,
                                c.call.args,
                                bases_ref[i],
                                scr,
                                caps,
                                None,
                                false,
                            ) {
                                if transparent {
                                    scr.plan.make_transparent(toks.ctx[c.call.path_tok as usize]);
                                }
                                let maybe_chain = scr.plan.n_tok > 0
                                    && match c.entry {
                                        crate::parse::ENTRY_STMTS => plan_contains_bang(&scr.plan.ops, toks),
                                        crate::parse::ENTRY_EXPR => {
                                            plan_starts_with_macro_call(&scr.plan.ops, toks)
                                                || plan_starts_with_brace_and_bang(&scr.plan.ops, toks)
                                        }
                                        _ => plan_starts_with_macro_call(&scr.plan.ops, toks),
                                    };
                                if maybe_chain
                                    && let Some(ch) = self.try_chain_body_call(
                                        c,
                                        arm,
                                        bases_ref[i],
                                        wid as u16,
                                        scr,
                                        arena,
                                        &mut memo,
                                    )
                                {
                                    // SAFETY: `rule_idxs` has distinct indices disjoint from `built`, each claimed once.
                                    unsafe { plan_ptr.write(i, BodyPlan::Chained(ch)) };
                                    continue;
                                }
                                let op_lo = arena.ops.len() as u32;
                                arena.ops.extend_from_slice(&scr.plan.ops);
                                let op_hi = arena.ops.len() as u32;
                                let sl = RuleSlice { wid: wid as u16, op_lo, op_hi, n_tok: scr.plan.n_tok, arm };
                                // SAFETY: `rule_idxs` has distinct indices disjoint from `built`, each claimed once.
                                unsafe { plan_ptr.write(i, BodyPlan::Rules(sl)) };
                            }
                        }
                    }
                });
                loop {
                    let b = built_next.fetch_add(1, Ordering::Relaxed);
                    if b >= n_built_blocks {
                        break;
                    }
                    let lo_k = b * BUILT_BLOCK;
                    let hi_k = (lo_k + BUILT_BLOCK).min(n_built);
                    for &idx in &built_ref[lo_k..hi_k] {
                        let i = idx as usize;
                        let c = &calls[i];
                        let id = self.macros[c.m as usize].builtin;
                        match id {
                            builtins::BI_CFG => {
                                let cr = if c.call.node == NONE { 0 } else { self.crate_of(c.call.node) as usize };
                                let (lo, mut hi) = c.call.args;
                                if hi > lo + 1 && toks.kind[hi - 1] == kind::PUNCT && toks.aux[hi - 1] == b',' as u32 {
                                    hi -= 1;
                                }
                                if let Ok(v) = (crate::cfg::CfgCx { t: toks, src, syms: &self.syms })
                                    .eval(&self.crates[cr].cfg, lo, hi)
                                {
                                    // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                    unsafe { plan_ptr.write(i, BodyPlan::SingleTok(SinglePlan::Bool(v))) };
                                    continue;
                                }
                            }
                            builtins::BI_LINE => {
                                if let Some((f, lo)) = self.locate_call_file_and_lo(&c.call) {
                                    let line = self.locate_line_at(f, lo);
                                    // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                    unsafe { plan_ptr.write(i, BodyPlan::SingleTok(SinglePlan::Int(line))) };
                                    continue;
                                }
                            }
                            builtins::BI_COLUMN => {
                                if let Some((f, lo)) = self.locate_call_file_and_lo(&c.call) {
                                    let col = self.locate_col_at(f, lo);
                                    // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                    unsafe { plan_ptr.write(i, BodyPlan::SingleTok(SinglePlan::Int(col))) };
                                    continue;
                                }
                            }
                            builtins::BI_FILE => {
                                if let Some((f, _)) = self.locate_call_file_and_lo(&c.call) {
                                    // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                    unsafe { plan_ptr.write(i, BodyPlan::SingleTok(SinglePlan::File(f as u32))) };
                                    continue;
                                }
                            }
                            builtins::BI_MODULE_PATH => {
                                let mk = self.enclosing_mod_node(c.call.node);
                                // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                unsafe { plan_ptr.write(i, BodyPlan::SingleTok(SinglePlan::ModPath(mk))) };
                                continue;
                            }
                            builtins::BI_STRINGIFY => {
                                let (lo, hi) = c.call.args;
                                let s = crate::print::tts_to_string(toks, src, &self.syms, lo, hi);
                                let blo = arena.lit_bytes.len() as u32;
                                builtins::push_quoted_str_bytes(s.as_bytes(), &mut arena.lit_bytes);
                                let bhi = arena.lit_bytes.len() as u32;
                                // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                unsafe {
                                    plan_ptr.write(i, BodyPlan::SingleTok(SinglePlan::ExtLit(wid as u16, blo, bhi)));
                                }
                                continue;
                            }
                            builtins::BI_CONCAT => {
                                let (lo, hi) = c.call.args;
                                if let Ok(s) = builtins::lit::concat_string(self, &c.call, lo, hi) {
                                    let blo = arena.lit_bytes.len() as u32;
                                    builtins::push_quoted_str_bytes(s.as_bytes(), &mut arena.lit_bytes);
                                    let bhi = arena.lit_bytes.len() as u32;
                                    // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                    unsafe {
                                        plan_ptr.write(
                                            i,
                                            BodyPlan::SingleTok(SinglePlan::ExtLit(wid as u16, blo, bhi)),
                                        );
                                    }
                                    continue;
                                }
                            }
                            builtins::BI_ENV => {
                                let (lo, hi) = c.call.args;
                                if let Ok(s) = builtins::lit::env_value(self, &c.call, lo, hi) {
                                    let blo = arena.lit_bytes.len() as u32;
                                    builtins::push_quoted_str_bytes(s.as_bytes(), &mut arena.lit_bytes);
                                    let bhi = arena.lit_bytes.len() as u32;
                                    // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                    unsafe {
                                        plan_ptr.write(
                                            i,
                                            BodyPlan::SingleTok(SinglePlan::ExtLit(wid as u16, blo, bhi)),
                                        );
                                    }
                                    continue;
                                }
                            }
                            builtins::BI_FORMAT_ARGS | builtins::BI_FORMAT_ARGS_NL | builtins::BI_CONST_FORMAT_ARGS
                                if c.entry == crate::parse::ENTRY_EXPR =>
                            {
                                let plan = match builtins::format::plan_body_format(self, c.m, id, &c.call, bases_ref[i]) {
                                    builtins::format::BodyFormatPlan::Direct(fmt) => BodyPlan::DirectFormat(fmt),
                                    builtins::format::BodyFormatPlan::Planned(p, r) => BodyPlan::Builtin(p, r),
                                };
                                // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                                unsafe { plan_ptr.write(i, plan) };
                                continue;
                            }
                            _ => {}
                        }
                        let mut p = Box::new(BuiltinPlan::new(bases_ref[i]));
                        let r = builtins::plan_builtin(self, c.m, id, &c.call, &mut p);
                        // SAFETY: `built` has distinct indices disjoint from `rule_idxs`, each claimed once.
                        unsafe { plan_ptr.write(i, BodyPlan::Builtin(p, r)) };
                    }
                }
            };
            // Weight heavy `quote!`/`macro_rules!` TT-muncher rounds by argument token count so medium-N rounds
            // (`76..250` calls with tens of thousands of chained tokens) run in parallel instead of serially on 1 core.
            let work_units = (n_rules + n_built).max(total_rule_arg_toks / 4);
            if worker_arenas.len() < self.pool.threads() {
                work(0);
            } else {
                self.par(work_units, &work);
            }
        });
        (plans, bases)
    }

    /// Attempts token-space DFS chaining for a body `macro_rules!` expansion whose output consists of unattributed
    /// macro call(s) (single call in `ENTRY_EXPR`/`ENTRY_TYPE`/`ENTRY_PAT`, or pure/mixed statement lists containing
    /// plain `;`-terminated statements + unattributed statement macro calls in `ENTRY_STMTS`, e.g. `quote_each_token!`
    /// emitting `push_ident(...); quote_each_token!(...);`). Returns `None` without mutating `scr.plan` or `arena` if
    /// step 0 has no chainable macro call.
    #[allow(clippy::too_many_arguments)]
    fn try_chain_body_call(
        &self,
        c: &BodyCall,
        arm0: u32,
        old_base: u32,
        wid: u16,
        scr: &mut ExpandScratch,
        arena: &mut WorkerArena,
        memo: &mut super::scope::ResolveCtxMemo<'_>,
    ) -> Option<ChainSlice> {
        let WorkerArena { toks: arena_toks, steps: arena_steps, chain: cs, .. } = arena;
        let allow_multi = c.entry == crate::parse::ENTRY_STMTS;
        let allow_outer_brace = matches!(c.entry, crate::parse::ENTRY_STMTS | crate::parse::ENTRY_EXPR);
        let n0 = scr.plan.n_tok as usize;
        if n0 == 0 || n0 > MAX_BODY_CHAIN_TOKS {
            return None;
        }
        cs.toks.clear();
        let src0 = SrcCols::of(&self.toks);
        let dst0 = Cols::spare(&mut cs.toks, n0);
        // SAFETY: `dst0` owns `0..n0` of `cs.toks`; `src0` reads immutable `self.toks`.
        unsafe {
            write_plan_raw_rebased(&scr.plan.ops, src0, &dst0, 0, old_base, BODY_PROV);
            cs.toks.set_len(n0);
        }
        let Some(first_multi) =
            scan_chain_pieces_into(&cs.toks, 0, n0, allow_multi, allow_outer_brace, &mut cs.first_pieces)
        else {
            return None;
        };
        cs.local_steps.clear();
        cs.prov_step.clear();
        let n_cls0 = self.prog.macro_classes(c.m).len();
        cs.local_steps.push(ChainStep {
            m: c.m,
            call_tok: c.call.path_tok,
            call_ctx: self.toks.ctx[c.call.path_tok as usize],
        });
        cs.prov_step.resize(n_cls0, 0);

        let resolve_sub = |call: &PureCall,
                           scratch: &Toks,
                           local_steps: &[ChainStep],
                           prov_step: &[u16],
                           memo: &mut super::scope::ResolveCtxMemo<'_>|
         -> Option<u32> {
            let ctx_macro = |ctx: u32| -> Option<u32> {
                if ctx & BODY_PROV != 0 {
                    let s = *prov_step.get((ctx & !BODY_PROV) as usize)? as usize;
                    Some(local_steps[s].m)
                } else {
                    self.hyg.dollar_crate_macro(ctx)
                }
            };
            let dollar = if call.segs[0].0 == DOLLAR_CRATE {
                let m = ctx_macro(scratch.ctx[call.segs[0].1 as usize])?;
                Some(self.macros[m as usize].crate_id)
            } else {
                None
            };
            let local_inner_mid = if call.segs.len() == 1 && !call.global {
                ctx_macro(scratch.ctx[call.segs[0].1 as usize])
            } else {
                None
            };
            let m = self.resolve_path_global_memo(c.node, &call.segs, call.global, dollar, local_inner_mid, memo)?;
            if self.macros[m as usize].builtin != 0 || self.pm_is(m) {
                return None;
            }
            if scratch.kind[call.args.0..call.args.1].contains(&kind::DOC) {
                return None;
            }
            Some(m)
        };

        // Bail out immediately (zero arena writes, keeping `scr.plan` untouched!) if none of step 0's macro calls
        // resolve to a chainable `macro_rules!` macro (e.g. `format_args!(...)` or a proc macro).
        cs.first_resolved.clear();
        let mut any_chainable = false;
        for piece in &cs.first_pieces {
            let rm = match piece {
                StmtPiece::Call(fc) => resolve_sub(fc, &cs.toks, &cs.local_steps, &cs.prov_step, memo),
                StmtPiece::Raw(..) => None,
            };
            any_chainable |= rm.is_some();
            cs.first_resolved.push(rm);
        }
        if !any_chainable {
            return None;
        }

        let tok_lo = arena_toks.len() as u32;
        let step_lo = arena_steps.len() as u32;
        cs.stack.clear();
        for (piece, rm) in cs.first_pieces.drain(..).zip(cs.first_resolved.drain(..)).rev() {
            cs.stack.push((piece, rm, 1, first_multi));
        }

        let def_src = SrcCols::of(&self.toks);
        let caps = ExpandCaps::default();
        let mut steps_done = 0usize;
        let mut out_toks = 0usize;
        while let Some((piece, pre_m, depth, cur_multi)) = cs.stack.pop() {
            let pc = match piece {
                StmtPiece::Raw(rlo, rhi, semi_tok) => {
                    append_toks_range(arena_toks, &cs.toks, rlo, rhi);
                    out_toks += rhi - rlo;
                    if let Some(st) = semi_tok
                        && rlo < rhi
                        && !ends_with_semi(&cs.toks, rlo, rhi)
                        && !starts_with_item_or_let(&cs.toks, rlo)
                    {
                        append_toks_range(arena_toks, &cs.toks, st as usize, st as usize + 1);
                        out_toks += 1;
                    }
                    continue;
                }
                StmtPiece::Call(pc) => pc,
            };
            let can_expand = depth <= MAX_BODY_CHAIN_DEPTH
                && steps_done < MAX_BODY_CHAIN_STEPS
                && out_toks < MAX_BODY_CHAIN_TOKS
                && cs.toks.len() < MAX_BODY_CHAIN_TOKS * 4;
            let m2 = if can_expand {
                pre_m.or_else(|| resolve_sub(&pc, &cs.toks, &cs.local_steps, &cs.prov_step, memo))
            } else {
                None
            };
            if let Some(m2) = m2 {
                let prov_base = BODY_PROV | (cs.prov_step.len() as u32);
                let n_cls = self.prog.macro_classes(m2).len();
                if cs.prov_step.len() + n_cls <= 0x7FFF_FFFF
                    && plan_rules_in_with(
                        &self.prog,
                        m2,
                        &cs.toks,
                        &self.toks,
                        &self.src,
                        pc.args,
                        prov_base,
                        scr,
                        caps,
                        None,
                        false,
                    )
                    .is_ok()
                {
                    let prev_steps = cs.local_steps.len();
                    let prev_prov = cs.prov_step.len();
                    let call_ctx = cs.toks.ctx[pc.path_tok as usize];
                    if self.prog.macros[m2 as usize][2] & crate::program::MF_TRANSPARENT != 0 {
                        scr.plan.make_transparent(call_ctx);
                    }
                    let step_idx = prev_steps as u16;
                    cs.local_steps.push(ChainStep { m: m2, call_tok: c.call.path_tok, call_ctx });
                    cs.prov_step.resize(prev_prov + n_cls, step_idx);
                    let n = scr.plan.n_tok as usize;
                    if n == 0 {
                        if pc.tail_expr {
                            // A non-braced tail macro inside `{ ... }` is in `ENTRY_EXPR` position: an empty
                            // expansion is a syntax error, so emit `pc` verbatim for normal `ENTRY_EXPR` parsing.
                            cs.local_steps.truncate(prev_steps);
                            cs.prov_step.truncate(prev_prov);
                        } else {
                            steps_done += 1;
                            continue;
                        }
                    } else {
                        let nlo = cs.toks.len();
                        let (args_src, dst) = Cols::spare_with_src(&mut cs.toks, n);
                        // SAFETY: `dst` owns `nlo..nlo + n`; `args_src` reads `0..nlo`; `def_src` reads immutable `self.toks`.
                        unsafe {
                            write_plan_raw_in(&scr.plan.ops, def_src, args_src, &dst, 0);
                            cs.toks.set_len(nlo + n);
                        }
                        let nhi = nlo + n;
                        let child_multi = cur_multi && !pc.tail_expr;
                        if depth < MAX_BODY_CHAIN_DEPTH
                            && steps_done < MAX_BODY_CHAIN_STEPS
                            && let Some(sub_multi) = scan_chain_pieces_into(
                                &cs.toks,
                                nlo,
                                nhi,
                                child_multi,
                                allow_outer_brace,
                                &mut cs.sub_pieces,
                            )
                        {
                            // Propagate `tail_expr` if we matched a single unbraced nested call inside `tail_expr`.
                            if pc.tail_expr && !sub_multi {
                                for sp in &mut cs.sub_pieces {
                                    if let StmtPiece::Call(sc) = sp {
                                        sc.tail_expr = true;
                                    }
                                }
                            }
                            if let (Some(st), Some(last)) = (pc.semi_tok, cs.sub_pieces.last_mut()) {
                                match last {
                                    StmtPiece::Call(sc) if sc.semi_tok.is_none() => sc.semi_tok = Some(st),
                                    StmtPiece::Raw(_, _, rs) if rs.is_none() => *rs = Some(st),
                                    _ => {}
                                }
                            }
                            steps_done += 1;
                            for sp in cs.sub_pieces.drain(..).rev() {
                                cs.stack.push((sp, None, depth + 1, sub_multi));
                            }
                            continue;
                        }
                        if pc.tail_expr {
                            // Non-braced block tail expression (`{ m!() }`) whose expansion did not unwrap as a single
                            // `{ ... }` block: do not inline raw tokens into the enclosing block (which would illegally
                            // allow statement lists like `{ let x = 1; x }`), fall back to normal `ENTRY_EXPR` parsing.
                            cs.toks.truncate(nlo);
                            cs.local_steps.truncate(prev_steps);
                            cs.prov_step.truncate(prev_prov);
                        } else {
                            steps_done += 1;
                            append_toks_range(arena_toks, &cs.toks, nlo, nhi);
                            out_toks += n;
                            if let Some(st) = pc.semi_tok
                                && !ends_with_semi(&cs.toks, nlo, nhi)
                                && !starts_with_item_or_let(&cs.toks, nlo)
                            {
                                append_toks_range(arena_toks, &cs.toks, st as usize, st as usize + 1);
                                out_toks += 1;
                            }
                            continue;
                        }
                    }
                }
            }
            // Fallback: emit this unexpanded call (including any trailing `;`) verbatim for the next round.
            append_toks_range(arena_toks, &cs.toks, pc.call_lo, pc.call_end);
            out_toks += pc.call_end - pc.call_lo;
        }
        arena_steps.extend_from_slice(&cs.local_steps);
        Some(ChainSlice {
            wid,
            tok_lo,
            tok_hi: arena_toks.len() as u32,
            step_lo,
            step_hi: arena_steps.len() as u32,
            arm: arm0,
        })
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
        let plans = self.par_map_blocks(calls.len(), 8, calls.len(), |i| {
            let (_, m, call) = calls[i];
            let id = self.macros[m as usize].builtin;
            if id == builtins::BI_INCLUDE {
                Some(CallPlan::Include(builtins::read_include(self, &call)))
            } else if !builtins::is_item(id) {
                let mut p = BuiltinPlan::new(bases[i]);
                let r = builtins::plan_builtin(self, m, id, &call, &mut p);
                Some(CallPlan::Builtin(Box::new(p), r))
            } else {
                None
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
        let mut builtin_res: Vec<(u32, u32)> = Vec::new();
        let mut end = self.toks.len();
        for (i, (&(node, m, call), plan)) in calls.iter().zip(plans).enumerate() {
            let start = end;
            let r = match plan {
                Some(CallPlan::Builtin(p, r)) if !eager(&r) => {
                    self.commit_builtin_plan(p, r, start, &mut end, &mut placed, &mut builtin_res)
                }
                Some(CallPlan::Include(Ok((path, bytes)))) => {
                    self.flush(&mut placed, end, &mut builtin_res);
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
                                let mapped = if Toks::is_sym(k, a) {
                                    let id = a as usize;
                                    let mut g = sym_map[id];
                                    if g == NONE {
                                        let (slo_b, shi_b) = (sym_lo[id], sym_hi[id]);
                                        if slo_b >= inc_fs[slot_idx] && shi_b <= inc_fs[slot_idx + 1] {
                                            g = self.syms.intern_at(
                                                &self.src,
                                                slo_b.wrapping_add(shift),
                                                shi_b.wrapping_add(shift),
                                            );
                                        } else {
                                            let text = &inc_bytes[slo_b as usize..shi_b as usize];
                                            g = self.syms.intern(&mut self.src, text);
                                        }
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
                Some(CallPlan::Include(Err(msg))) if !msg.starts_with(builtins::EAGER) => Err(msg),
                _ => self.expand_in_place(m, &call, None, true, &mut placed, &mut end, &mut builtin_res),
            };
            match r {
                Ok(arm) => {
                    // What `out_of` records for a builtin (it leaves `last` at its default).
                    outs.push(Out::new(start as u32, end as u32, node, m, arm, 0, (0, 0)));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.fail_call(node, start, msg, &mut st.failed);
                    end = start;
                }
            }
        }
        self.flush(&mut placed, end, &mut builtin_res);
        if let Some(Ok((out, _))) = inc_lex
            && out.token_count() >= 16_384
        {
            self.push_bg_drop(std::thread::spawn(move || drop((out, inc_bytes))));
        }
    }

    fn fail_call(&mut self, node: u32, start: usize, msg: String, failed: &mut usize) {
        if self.toks.len() > start {
            self.truncate_toks(start);
        }
        self.diags.push(Diag { node, msg });
        *failed += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_in_place(
        &mut self,
        m: u32,
        call: &Call,
        base: Option<u32>,
        in_items: bool,
        placed: &mut Vec<(usize, Placed)>,
        end: &mut usize,
        builtin_res: &mut Vec<(u32, u32)>,
    ) -> Result<u32, String> {
        self.expand_in_place_with(m, call, base, in_items, placed, end, &[], &[], builtin_res)
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_in_place_with(
        &mut self,
        m: u32,
        call: &Call,
        base: Option<u32>,
        in_items: bool,
        placed: &mut Vec<(usize, Placed)>,
        end: &mut usize,
        worker_arenas: &[WorkerArena],
        real_ctxs: &[u32],
        builtin_res: &mut Vec<(u32, u32)>,
    ) -> Result<u32, String> {
        self.flush_with(placed, *end, worker_arenas, real_ctxs, builtin_res);
        let r = self.expand_call(m, call, base, in_items);
        *end = self.toks.len();
        r
    }

    /// Applies a pre-planned builtin's side effects and queues its tokens at `start` (or drops them on error).
    fn commit_builtin_plan(
        &mut self,
        mut p: Box<BuiltinPlan>,
        r: Result<(), String>,
        start: usize,
        end: &mut usize,
        placed: &mut Vec<(usize, Placed)>,
        builtin_res: &mut Vec<(u32, u32)>,
    ) -> Result<u32, String> {
        let old_base = p.base;
        let new_base = if p.begin.is_some() {
            let nb = self.hyg.ctx.len() as u32;
            p.base = nb;
            nb
        } else {
            old_base
        };
        let (rlo, rhi) = self.apply_effects_into(&mut p, builtin_res);
        r.map(|()| {
            *end += p.n_tok as usize;
            placed.push((start, Placed::Builtin(p, rlo, rhi, old_base, new_base)));
            0
        })
    }

    /// Writes the outputs `placed` (each at its first token; together the buffer's tokens up to `end`) in parallel,
    /// and empties it.
    fn flush(&mut self, placed: &mut Vec<(usize, Placed)>, end: usize, builtin_res: &mut Vec<(u32, u32)>) {
        self.flush_with(placed, end, &[], &[], builtin_res);
    }

    fn flush_with(
        &mut self,
        placed: &mut Vec<(usize, Placed)>,
        end: usize,
        worker_arenas: &[WorkerArena],
        real_ctxs: &[u32],
        builtin_res: &mut Vec<(u32, u32)>,
    ) {
        if placed.is_empty() {
            builtin_res.clear();
            return;
        }
        let base = self.toks.len();
        debug_assert_eq!(placed[0].0, base, "outputs placed from the buffer's end");
        let pool = self.pool;
        let (src, cols) = Cols::spare_with_src(&mut self.toks, end - base);
        let list = &*placed;
        let res_slice = &builtin_res[..];
        // Waking the pool costs tens of microseconds: small rounds are written here.
        const FLUSH_BLOCK: usize = 16;
        let n_blocks = list.len().div_ceil(FLUSH_BLOCK);
        let total_toks = end - base;
        let weight = if total_toks >= FLUSH_PAR_TOKENS { total_toks / 256 } else { 0 };
        let mut order: Vec<usize> = (0..n_blocks).collect();
        if weight >= 64 && n_blocks >= 4 {
            order.sort_unstable_by_key(|&blk| {
                let lo_j = blk * FLUSH_BLOCK;
                let hi_j = (lo_j + FLUSH_BLOCK).min(list.len());
                let blk_end = if hi_j < list.len() { list[hi_j].0 } else { end };
                std::cmp::Reverse(blk_end - list[lo_j].0)
            });
        }
        Self::par_each_on(pool, n_blocks, weight, |k| {
            let blk = order[k];
            let lo_j = blk * FLUSH_BLOCK;
            let hi_j = (lo_j + FLUSH_BLOCK).min(list.len());
            for (at, w) in &list[lo_j..hi_j] {
                // SAFETY: each output owns `at..` its size of the spare range (the places come from a running sum of
                // the sizes, ending at `end`); `src` reads only `0..base` from the same raw-pointer provenance.
                unsafe {
                    match w {
                        Placed::RulesSlice(wid, lo, hi, old_base, new_base) => {
                            let ops = &worker_arenas[*wid as usize].ops[*lo as usize..*hi as usize];
                            write_plan_raw_rebased(ops, src, &cols, at - base, *old_base, *new_base);
                        }
                        Placed::Chained(wid, tlo, thi, rlo) => {
                            let st = &worker_arenas[*wid as usize].toks;
                            let (s, c, d) = (*tlo as usize, (*thi - *tlo) as usize, at - base);
                            if c > 0 {
                                std::ptr::copy_nonoverlapping(st.kind.as_ptr().add(s), cols.kind.as_ptr().add(d), c);
                                std::ptr::copy_nonoverlapping(st.flags.as_ptr().add(s), cols.flags.as_ptr().add(d), c);
                                debug_assert_eq!(st.lo.prefix_len(), 0);
                                debug_assert_eq!(st.hi.prefix_len(), 0);
                                std::ptr::copy_nonoverlapping(st.lo.tail().as_ptr().add(s), cols.lo.as_ptr().add(d), c);
                                std::ptr::copy_nonoverlapping(st.hi.tail().as_ptr().add(s), cols.hi.as_ptr().add(d), c);
                                std::ptr::copy_nonoverlapping(st.aux.as_ptr().add(s), cols.aux.as_ptr().add(d), c);
                                let rbase = *rlo as usize;
                                let dst_ctx = cols.ctx.as_ptr().add(d);
                                for (j, &cv) in st.ctx[s..s + c].iter().enumerate() {
                                    *dst_ctx.add(j) = if cv & BODY_PROV != 0 {
                                        real_ctxs[rbase + (cv & !BODY_PROV) as usize]
                                    } else {
                                        cv
                                    };
                                }
                            }
                        }
                        Placed::Single(kd, lo, hi, aux, ctx) => {
                            let d = at - base;
                            cols.kind.set(d, *kd);
                            cols.flags.set(d, 0);
                            cols.lo.set(d, *lo);
                            cols.hi.set(d, *hi);
                            cols.aux.set(d, *aux);
                            cols.ctx.set(d, *ctx);
                        }
                        Placed::Builtin(p, rlo, rhi, old_base, new_base) => {
                            p.write_raw_rebased(
                                &res_slice[*rlo as usize..*rhi as usize],
                                src,
                                &cols,
                                at - base,
                                *old_base,
                                *new_base,
                            );
                        }
                        Placed::StagedPm(st, local_base, shift, has_local) => {
                            let c = st.len();
                            if c > 0 {
                                let d = at - base;
                                std::ptr::copy_nonoverlapping(st.kind.as_ptr(), cols.kind.as_ptr().add(d), c);
                                std::ptr::copy_nonoverlapping(st.flags.as_ptr(), cols.flags.as_ptr().add(d), c);
                                std::ptr::copy_nonoverlapping(st.aux.as_ptr(), cols.aux.as_ptr().add(d), c);
                                std::ptr::copy_nonoverlapping(st.ctx.as_ptr(), cols.ctx.as_ptr().add(d), c);
                                debug_assert_eq!(st.lo.prefix_len(), 0);
                                debug_assert_eq!(st.hi.prefix_len(), 0);
                                if *shift == 0 || !*has_local {
                                    std::ptr::copy_nonoverlapping(st.lo.tail().as_ptr(), cols.lo.as_ptr().add(d), c);
                                    std::ptr::copy_nonoverlapping(st.hi.tail().as_ptr(), cols.hi.as_ptr().add(d), c);
                                } else {
                                    let slo = st.lo.tail();
                                    let shi = st.hi.tail();
                                    let dlo = cols.lo.as_ptr().add(d);
                                    let dhi = cols.hi.as_ptr().add(d);
                                    let (lb, sh) = (*local_base, *shift);
                                    for j in 0..c {
                                        let lo = slo[j];
                                        let adj = if lo >= lb { sh } else { 0 };
                                        *dlo.add(j) = lo.wrapping_add(adj);
                                        *dhi.add(j) = shi[j].wrapping_add(adj);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
        // SAFETY: every token of `base..end` was written by exactly one output.
        unsafe { self.toks.set_len(end) };
        builtin_res.clear();
        let has_boxed = placed.iter().any(|(_, w)| matches!(w, Placed::Builtin(..) | Placed::StagedPm(..)));
        if (placed.len() >= 2048 || total_toks >= 16_384) && has_boxed && !concorde_cpu::is_beside() {
            let old = std::mem::take(placed);
            self.push_bg_drop(std::thread::spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                drop(old);
            }));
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

/// Reusable per-worker scratch buffers for [`Expander::try_chain_body_call`] (zero per-call heap allocations).
#[derive(Default)]
struct ChainScratch {
    toks: Toks,
    first_pieces: Vec<StmtPiece>,
    first_resolved: Vec<Option<u32>>,
    sub_pieces: Vec<StmtPiece>,
    local_steps: Vec<ChainStep>,
    prov_step: Vec<u16>,
    stack: Vec<(StmtPiece, Option<u32>, u16, bool)>,
}

/// One piece of a statement-list expansion: either a verbatim non-macro statement slice (with optional inherited
/// trailing `;`) or an unattributed statement-position macro invocation to chain inline.
enum StmtPiece {
    Raw(usize, usize, Option<u32>),
    Call(PureCall),
}

/// One unattributed macro call parsed out of a token slice (`scan_stmt_pieces_into`).
struct PureCall {
    segs: CallSegs,
    global: bool,
    args: (usize, usize),
    path_tok: u32,
    call_lo: usize,
    call_end: usize,
    semi_tok: Option<u32>,
    /// True for a trailing non-braced, semicolon-free call inside an unwrapped `{ ... }` block (`{ m!() }`), which
    /// sits in `ENTRY_EXPR` (not `ENTRY_STMTS`) position.
    tail_expr: bool,
}

/// Zero-copy O(ops) pre-filter for `ENTRY_STMTS` expansions: returns `true` iff any template/emitted token in `ops`
/// contains `PUNCT '!'`, catching both pure-macro outputs and mixed `stmt; tail_macro!(...);` TT-munchers like
/// `quote_each_token!` while skipping ~90% of plain statement outputs without materializing tokens.
#[inline]
fn plan_contains_bang(ops: &[PlanOp], toks: &Toks) -> bool {
    for &o in ops {
        match o[0] & 0xFF {
            P_COPY_DEF => {
                let s = o[1] as usize;
                let e = s + o[2] as usize;
                let kinds = &toks.kind[s..e];
                let auxs = &toks.aux[s..e];
                for j in 0..kinds.len() {
                    if kinds[j] == kind::PUNCT && auxs[j] == b'!' as u32 {
                        return true;
                    }
                }
            }
            P_EMIT => {
                if ((o[0] >> 8) & 0xFF) as u8 == kind::PUNCT && o[3] == b'!' as u32 {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Zero-copy O(1)+O(ops) pre-filter for brace-wrapped `ENTRY_EXPR` expansions (`{ let mut _s = ...; munch!(...); _s }`):
/// checks the first token is `{` (`OPEN_BRACE`) and that the template/emitted ops contain `'!'`.
#[inline]
fn plan_starts_with_brace_and_bang(ops: &[PlanOp], toks: &Toks) -> bool {
    for &o in ops {
        match o[0] & 0xFF {
            P_COPY_DEF | P_COPY_ARG => {
                if o[2] == 0 {
                    continue;
                }
                return toks.kind[o[1] as usize] == kind::OPEN_BRACE && plan_contains_bang(ops, toks);
            }
            P_EMIT => {
                return ((o[0] >> 8) & 0xFF) as u8 == kind::OPEN_BRACE && plan_contains_bang(ops, toks);
            }
            _ => return false,
        }
    }
    false
}

/// Zero-copy O(1) pre-filter directly over `PlanOp`s: returns `true` iff the planned output begins with
/// `[::]? ident (:: ident)* ! <open-delim>`, skipping `write_plan_raw_rebased` materialization on ~95% of body calls.
#[inline]
fn plan_starts_with_macro_call(ops: &[PlanOp], toks: &Toks) -> bool {
    let (mut oi, mut sub) = (0usize, 0usize);
    let mut next_tok = || -> Option<(u8, u32)> {
        while oi < ops.len() {
            let o = ops[oi];
            match o[0] & 0xFF {
                P_COPY_DEF | P_COPY_ARG => {
                    let len = o[2] as usize;
                    if sub < len {
                        let s = o[1] as usize + sub;
                        sub += 1;
                        return Some((toks.kind[s], toks.aux[s]));
                    }
                    oi += 1;
                    sub = 0;
                }
                P_EMIT => {
                    oi += 1;
                    sub = 0;
                    return Some((((o[0] >> 8) & 0xFF) as u8, o[3]));
                }
                _ => return None,
            }
        }
        None
    };
    let Some(mut cur) = next_tok() else { return false };
    if cur.0 == kind::PUNCT && cur.1 == b':' as u32 {
        let Some(c2) = next_tok() else { return false };
        if c2.0 != kind::PUNCT || c2.1 != b':' as u32 {
            return false;
        }
        let Some(next) = next_tok() else { return false };
        cur = next;
    }
    if cur.0 != kind::IDENT {
        return false;
    }
    for _ in 0..8 {
        let Some((k1, a1)) = next_tok() else { return false };
        if k1 == kind::PUNCT && a1 == b'!' as u32 {
            return next_tok().is_some_and(|(k2, _)| kind::is_open(k2));
        }
        if k1 == kind::PUNCT && a1 == b':' as u32 {
            let Some((k2, a2)) = next_tok() else { return false };
            if k2 != kind::PUNCT || a2 != b':' as u32 {
                return false;
            }
            let Some((k3, _)) = next_tok() else { return false };
            if k3 != kind::IDENT {
                return false;
            }
            continue;
        }
        return false;
    }
    false
}

#[inline]
fn append_toks_range(dst: &mut Toks, src: &Toks, lo: usize, hi: usize) {
    if lo >= hi {
        return;
    }
    dst.kind.extend_from_slice(&src.kind[lo..hi]);
    dst.flags.extend_from_slice(&src.flags[lo..hi]);
    dst.lo.extend_from_slice(&src.lo[lo..hi]);
    dst.hi.extend_from_slice(&src.hi[lo..hi]);
    dst.aux.extend_from_slice(&src.aux[lo..hi]);
    dst.ctx.extend_from_slice(&src.ctx[lo..hi]);
}

#[inline]
fn ends_with_semi(t: &Toks, lo: usize, hi: usize) -> bool {
    hi > lo && t.kind[hi - 1] == kind::PUNCT && t.aux[hi - 1] == b';' as u32
}

#[inline]
fn starts_with_item_or_let(t: &Toks, lo: usize) -> bool {
    t.kind[lo] == kind::IDENT
        && matches!(
            t.aux[lo],
            KW_FN
                | KW_STRUCT
                | KW_ENUM
                | KW_TRAIT
                | KW_IMPL
                | KW_MOD
                | KW_TYPE
                | KW_USE
                | KW_EXTERN
                | KW_PUB
                | KW_CONST
                | KW_STATIC
                | KW_LET
        )
}

/// Whether token `k` can continue an expression starting with a brace-delimited macro call (`foo! { .. }.bar()`,
/// `foo! { .. } + 1`, `foo! { .. } as T`, `foo! { .. }?`), meaning the brace macro is NOT a standalone statement.
#[inline]
fn continues_expr_after_brace(t: &Toks, idx: usize) -> bool {
    let k = t.kind[idx];
    let a = t.aux[idx];
    if k == kind::IDENT {
        return a == KW_AS;
    }
    if k == kind::OPEN_PAREN || k == kind::OPEN_BRACKET {
        return true;
    }
    if k == kind::PUNCT {
        return matches!(
            a as u8,
            b'.' | b'?' | b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'<' | b'>' | b'=' | b'!'
        );
    }
    false
}

/// Scans `t[lo..hi]` for chainable macro pieces, optionally unwrapping a single outer `{ ... }` block (or `{ ... };`
/// in statement-list position) when `allow_outer_brace` is true (`ENTRY_EXPR` / `ENTRY_STMTS`, e.g. `quote!`, `vec!`,
/// `bug!`). Returns `Some(child_allow_multi)` on success, or `None` if no chainable macro call was found.
fn scan_chain_pieces_into(
    t: &Toks,
    lo: usize,
    hi: usize,
    allow_multi: bool,
    allow_outer_brace: bool,
    out: &mut Vec<StmtPiece>,
) -> Option<bool> {
    if allow_outer_brace && hi >= lo + 3 && t.kind[lo] == kind::OPEN_BRACE {
        let v = t.view();
        let close = group_end(&v, lo, hi);
        let whole_block = close + 1 == hi
            || (allow_multi
                && close + 2 == hi
                && t.kind[hi - 1] == kind::PUNCT
                && t.aux[hi - 1] == b';' as u32);
        if whole_block && scan_stmt_pieces_into(t, lo + 1, close, true, true, out) {
            out.insert(0, StmtPiece::Raw(lo, lo + 1, None));
            out.push(StmtPiece::Raw(close, hi, None));
            return Some(true);
        }
    }
    if scan_stmt_pieces_into(t, lo, hi, allow_multi, false, out) {
        Some(allow_multi)
    } else {
        None
    }
}

/// Splits `t[lo..hi]` into statement pieces (`StmtPiece::Raw` / `StmtPiece::Call`), returning `true` iff at least one
/// unattributed macro call was found and (when `!allow_multi`) the entire range is a single unattributed macro call.
///
/// In `ENTRY_STMTS` (`allow_multi == true`), supports mixed lists of plain `;`-terminated statements followed by
/// statement-position macro calls (e.g. `::quote::__private::push_ident(&mut _s, "x"); quote_each_token!(...);`),
/// aborting (`false`) if any statement begins with `#` (attributes/`#[cfg]`) or a macro-scoping item (`macro_rules!`,
/// `macro`, `use`, `mod`, `pub`, `extern`) so normal rounds handle scoping and `#[cfg]` with 100% soundness.
fn scan_stmt_pieces_into(
    t: &Toks,
    lo: usize,
    hi: usize,
    allow_multi: bool,
    in_block: bool,
    out: &mut Vec<StmtPiece>,
) -> bool {
    out.clear();
    let v = t.view();
    let punct = |j: usize, c: u8| t.kind[j] == kind::PUNCT && t.aux[j] == c as u32;
    let mut i = lo;
    let mut any_call = false;
    while i < hi {
        if allow_multi && punct(i, b';') {
            out.push(StmtPiece::Raw(i, i + 1, None));
            i += 1;
            continue;
        }
        // Try parsing an unattributed macro call `[::]? ident (:: ident)* ! <delim-group> [;]?` starting at `i`.
        let mut matched_call: Option<(PureCall, usize)> = None;
        {
            let call_lo = i;
            let mut p = i;
            let mut global = false;
            if punct(p, b':') && p + 1 < hi && punct(p + 1, b':') {
                global = true;
                p += 2;
            }
            let path_start = p;
            let mut j = p;
            let mut n_segs = 0usize;
            while j < hi && t.kind[j] == kind::IDENT {
                n_segs += 1;
                j += 1;
                if j + 1 < hi && punct(j, b':') && punct(j + 1, b':') {
                    j += 2;
                    continue;
                }
                break;
            }
            if n_segs > 0 && j + 1 < hi && punct(j, b'!') && kind::is_open(t.kind[j + 1]) {
                let open_kind = t.kind[j + 1];
                let close = group_end(&v, j + 1, hi);
                if close < hi {
                    let mut end = close + 1;
                    let mut semi_tok = None;
                    let valid_end = if end == hi {
                        true
                    } else if punct(end, b';') {
                        if allow_multi {
                            semi_tok = Some(end as u32);
                            end += 1;
                            true
                        } else {
                            false
                        }
                    } else {
                        allow_multi && open_kind == kind::OPEN_BRACE && !continues_expr_after_brace(t, end)
                    };
                    if valid_end {
                        let segs = if n_segs <= 4 {
                            let mut arr = [(0u32, 0u32); 4];
                            let mut q = path_start;
                            for slot in arr.iter_mut().take(n_segs) {
                                *slot = (t.aux[q], q as u32);
                                q += 3;
                            }
                            CallSegs::Inline(arr, n_segs as u8)
                        } else {
                            let mut sv = Vec::with_capacity(n_segs);
                            let mut q = path_start;
                            for _ in 0..n_segs {
                                sv.push((t.aux[q], q as u32));
                                q += 3;
                            }
                            CallSegs::Heap(sv)
                        };
                        let tail_expr =
                            in_block && end == hi && semi_tok.is_none() && open_kind != kind::OPEN_BRACE;
                        matched_call = Some((
                            PureCall {
                                segs,
                                global,
                                args: (j + 2, close),
                                path_tok: path_start as u32,
                                call_lo,
                                call_end: end,
                                semi_tok,
                                tail_expr,
                            },
                            end,
                        ));
                    }
                }
            }
        }
        if let Some((pc, end)) = matched_call {
            out.push(StmtPiece::Call(pc));
            any_call = true;
            i = end;
            if !allow_multi {
                return i == hi;
            }
            continue;
        }
        if !allow_multi {
            return false;
        }
        // Mixed statement list (`ENTRY_STMTS`): abort on attributes (`#`) or macro-scoping items (`macro_rules!`,
        // `macro`, `use`, `mod`, `pub`, `extern`) so normal rounds apply `#[cfg]` and register local macros first.
        if punct(i, b'#')
            || (t.kind[i] == kind::IDENT
                && matches!(t.aux[i], MACRO_RULES | KW_MACRO | KW_USE | KW_MOD | KW_PUB | KW_EXTERN))
        {
            return false;
        }
        // Consume one plain statement up to the next depth-0 `;` (or `hi` if it is a trailing expression).
        // Abort if any depth-0 token inside this span is `#` or a macro-scoping keyword (`macro_rules`, `macro`,
        // `use`, `mod`, `pub`, `extern`) so a brace-terminated item (`fn helper() {}`) can never hide a following
        // local `macro_rules!` or `use` before a macro call.
        let raw_lo = i;
        let mut p = i;
        while p < hi {
            let pk = t.kind[p];
            if kind::is_open(pk) {
                let close = group_end(&v, p, hi);
                if close >= hi {
                    return false;
                }
                p = close + 1;
                continue;
            }
            if pk == kind::PUNCT {
                let pa = t.aux[p];
                if pa == b';' as u32 {
                    p += 1;
                    break;
                }
                if pa == b'#' as u32 {
                    return false;
                }
            } else if pk == kind::IDENT
                && matches!(t.aux[p], MACRO_RULES | KW_MACRO | KW_USE | KW_MOD | KW_PUB | KW_EXTERN)
            {
                return false;
            }
            p += 1;
        }
        out.push(StmtPiece::Raw(raw_lo, p, None));
        i = p;
    }
    any_call
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::procmacro::{NO_FILE, PmOut, PmSpan, PmTok, spacing, tag};

    #[test]
    fn wave135_staged_pm_flush_matches_pm_commit_staged() {
        let make_ex = || {
            let mut arena = crate::arena::Arena::default();
            arena.head.push(k::FILE as u32);
            arena.parent.push(NONE);
            arena.size.push(1);
            arena.tok_lo.push(0);
            arena.tok_hi.push(0);
            arena.payload.push(0);
            Expander::new(ExpandInput {
                toks: Toks::default(),
                src: Source::new(b"fn seed() { let alpha = 1; }".to_vec()),
                syms: Symbols::default(),
                arena,
                crates: vec![],
            })
        };
        let sp = PmSpan { lo: 0, hi: 0, ctx: 0, file: NO_FILE };
        let base_sp = PmSpan { lo: 16, hi: 21, ctx: 0, file: 0 };
        let mk_stream = |prefix: &str, count: usize| -> Vec<PmTok> {
            let mut v = Vec::with_capacity(count * 3);
            for i in 0..count {
                v.push(PmTok {
                    tag: tag::IDENT,
                    text: "alpha".to_owned(),
                    spacing: spacing::ALONE,
                    span: base_sp,
                    ..Default::default()
                });
                v.push(PmTok {
                    tag: tag::OP,
                    text: "+".to_owned(),
                    spacing: spacing::ALONE,
                    span: sp,
                    ..Default::default()
                });
                v.push(PmTok {
                    tag: tag::IDENT,
                    text: format!("{prefix}_{i}"),
                    spacing: spacing::ALONE,
                    span: sp,
                    ..Default::default()
                });
            }
            v
        };
        let streams = vec![mk_stream("pm_a", 400), mk_stream("pm_b", 400), mk_stream("pm_c", 400)];
        let mk_results = || -> Vec<Option<Result<PmOut, String>>> {
            streams.iter().cloned().map(|t| Some(Ok(PmOut { tokens: Ok(t), diags: vec![] }))).collect()
        };
        let nodes = vec![0u32; streams.len()];

        // Reference: direct `pm_commit_staged` in serial order, interleaved with a single token between #1 and #2.
        let mut ex_ref = make_ex();
        let mut raw_ref = mk_results();
        let staged_ref = ex_ref.pm_stage_outputs(&nodes, &mut raw_ref);
        assert_eq!(staged_ref.len(), 3);
        let mut s_ref = staged_ref.into_iter().map(|o| o.unwrap().unwrap());
        ex_ref.pm_commit_staged(s_ref.next().unwrap());
        let (ilo, ihi) = ex_ref.src.add(b"99");
        let mid_sym = ex_ref.syms.intern(&mut ex_ref.src, b"mid_tok");
        ex_ref.toks.push(kind::IDENT, 0, ilo, ihi, mid_sym, 7);
        ex_ref.pm_commit_staged(s_ref.next().unwrap());
        ex_ref.pm_commit_staged(s_ref.next().unwrap());

        // Under test: `pm_prepare_staged` + `Placed::StagedPm` + `Placed::Single` flushed once via `flush_with`.
        let mut ex_bat = make_ex();
        let mut raw_bat = mk_results();
        let staged_bat = ex_bat.pm_stage_outputs(&nodes, &mut raw_bat);
        let mut s_bat = staged_bat.into_iter().map(|o| o.unwrap().unwrap());
        let mut placed: Vec<(usize, Placed)> = Vec::new();
        let mut end = ex_bat.toks.len();
        let (t0, lb0, sh0, hl0) = ex_bat.pm_prepare_staged(s_bat.next().unwrap());
        let n0 = t0.len();
        placed.push((end, Placed::StagedPm(Box::new(t0), lb0, sh0, hl0)));
        end += n0;

        let (ilo2, ihi2) = ex_bat.src.add(b"99");
        let mid_sym2 = ex_bat.syms.intern(&mut ex_bat.src, b"mid_tok");
        placed.push((end, Placed::Single(kind::IDENT, ilo2, ihi2, mid_sym2, 7)));
        end += 1;

        for st in s_bat {
            let (tk, lb, sh, hl) = ex_bat.pm_prepare_staged(st);
            let n = tk.len();
            placed.push((end, Placed::StagedPm(Box::new(tk), lb, sh, hl)));
            end += n;
        }
        let mut builtin_res = Vec::new();
        ex_bat.flush_with(&mut placed, end, &[], &[], &mut builtin_res);
        ex_bat.join_bg_drops();

        assert_eq!(ex_bat.toks.len(), ex_ref.toks.len());
        assert_eq!(ex_bat.toks.kind, ex_ref.toks.kind);
        assert_eq!(ex_bat.toks.flags, ex_ref.toks.flags);
        assert_eq!(ex_bat.toks.aux, ex_ref.toks.aux);
        assert_eq!(ex_bat.toks.ctx, ex_ref.toks.ctx);
        assert_eq!(ex_bat.src.ext, ex_ref.src.ext);
        for i in 0..ex_ref.toks.len() {
            assert_eq!(ex_bat.toks.lo[i], ex_ref.toks.lo[i], "lo mismatch at {i}");
            assert_eq!(ex_bat.toks.hi[i], ex_ref.toks.hi[i], "hi mismatch at {i}");
            assert_eq!(
                ex_bat.src.text(ex_bat.toks.lo[i], ex_bat.toks.hi[i]),
                ex_ref.src.text(ex_ref.toks.lo[i], ex_ref.toks.hi[i]),
                "text mismatch at {i}"
            );
        }
    }
}
