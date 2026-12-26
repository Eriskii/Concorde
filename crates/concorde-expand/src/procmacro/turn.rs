//! The proc-macro turn of a round (`round_with`: proc macros go when nothing else is left), on several hosts at once
//! (`PmHost::expand_many`). Every invocation of the turn is prepared in the order the turn expands them (attribute
//! macros on items in node order, then function-like calls, then derives): its hygiene contexts, its input, the items
//! it consumes marked dead. The host runs them side by side, and the turn's expansions are then made in the same order:
//! an item's builtin derives (on the CPU, as each comes), then each proc macro's output appended. Nothing an invocation
//! reads is written by another's output (outputs are parsed at the round's end), so the result is the turn's whatever
//! ran first, and whichever host ran it.
//!
//! A turn with a `macro_rules!` attribute or derive (`Custom::Rules`, whose expansions are made as they come) takes the
//! one-by-one path (`attrs.rs`).

use super::*;
use crate::arena::NONE as NO_NODE;
use crate::builtins::Call;
use crate::derive::{Gen, generate_with_custom};
use crate::driver::attrs::Custom;
use crate::driver::{Diag, Expander, Out, RoundStats};
use crate::tok::{DOLLAR_CRATE, kind};
use concorde_lex::cpu::CpuLexOutput;
use concorde_lex::sym::FIRST_DYNAMIC;

/// One step of an expansion of the turn.
enum Step {
    /// The output of prepared invocation `j` (`Prep::jobs`).
    Job(usize),
    /// An invocation that could not be prepared.
    Failed(String),
}

/// One expansion of the turn (one `Out`), prepared.
enum Unit {
    /// The derives of `item`: its builtin derives, then its proc-macro derives in list order (`custom_derives`).
    /// `eager`: method bodies made at once (derives before an attribute macro, which consumes the item).
    /// `builtin`: index into `Done::builtins` when the item's builtin derives were pre-generated and lexed in one batch.
    Derive { item: u32, steps: Vec<Step>, eager: bool, builtin: Option<usize> },
    /// An attribute macro on `item`: the derives written before it (`derive_first`, made with `dead` as it was before
    /// the turn marked the item, `before`), then its own output.
    Attr { item: u32, m: u32, derives: Option<(Box<Unit>, Vec<u8>)>, step: Step, mixed: u32, stmts: bool },
    /// A function-like call.
    Bang { node: u32, m: u32, args: (u32, u32), step: Step },
}

/// Per-item entry in [`BatchedBuiltins`].
struct BatchedBuiltinEntry {
    lex_idx: Option<usize>,
    /// Precomputed `(rel_tok_off, derive_list_idx)` for `{ __concorde_body }` placeholders (computed in
    /// `lex_batched_builtins` while overlapping `pm_expand_many` so `pm_apply_builtin` skips scanning tokens).
    rel_defers: Vec<(u32, u32)>,
    lex_crate_sym: Option<u32>,
}

/// Pre-generated and single-call-lexed builtin derives for all top-level `Unit::Derive` items of one `pm_turn`.
struct BatchedBuiltins {
    bytes: Vec<u8>,
    fs: Vec<u32>,
    lexed: Result<Option<CpuLexOutput>, String>,
    sym_map: Vec<u32>,
    unknown_left: usize,
    bi_clone: u32,
    entries: Vec<Option<Result<Option<BatchedBuiltinEntry>, String>>>,
}

/// The turn's invocations and expansions, prepared.
#[derive(Default)]
struct Prep {
    jobs: Vec<PmJob>,
    decls: Vec<PmDecl>,
    units: Vec<Unit>,
}

impl Prep {
    fn job(&mut self, d: PmDecl, job: PmJob) -> Step {
        self.jobs.push(job);
        self.decls.push(d);
        Step::Job(self.jobs.len() - 1)
    }
}

impl Expander {
    /// The proc-macro turn of a round: attribute macros, then the function-like calls `calls`, then the derives of
    /// `derives`.
    pub(crate) fn pm_turn(
        &mut self,
        calls: &[(u32, u32, Call)],
        derives: &[u32],
        outs: &mut Vec<Out>,
        st: &mut RoundStats,
    ) {
        if self.pm_turn_has_rules(derives) {
            self.expand_attrs(outs, st, true);
            self.pm_calls(calls, outs, st);
            self.custom_derives(derives, outs, st);
            return;
        }
        let mut p = Prep::default();
        self.pm_prep_attrs(&mut p);
        let bang_arg_toks: usize = calls.iter().map(|(_, _, c)| c.args.1.saturating_sub(c.args.0)).sum();
        let inputs: Vec<Option<Vec<PmTok>>> = if calls.len() >= 16 || (calls.len() >= 2 && bang_arg_toks >= 512) {
            let _span = concorde_cpu::trace::span("pm_turn: prep bang inputs (parallel)");
            self.par_map_blocks(calls.len(), 1, (bang_arg_toks / 8).max(calls.len() * 4), |idx| {
                let (_, m, ref call) = calls[idx];
                self.pm_decl_ref(m)
                    .is_some_and(|d| d.kind == BANG)
                    .then(|| self.pm_tokens(&[input::Piece::Run(call.args.0, call.args.1)]))
            })
        } else {
            (0..calls.len()).map(|_| None).collect()
        };
        for ((node, m, call), input) in calls.iter().zip(inputs) {
            let step = self.pm_prep_bang_with(&mut p, *node, *m, call, input);
            p.units.push(Unit::Bang { node: *node, m: *m, args: (call.args.0 as u32, call.args.1 as u32), step });
        }
        let defer_bodies = self.opts.defer_bodies;
        let mut builtin_gens: Vec<Result<Option<Gen>, String>> = Vec::with_capacity(derives.len());
        if !derives.is_empty() {
            let prep_one = |memo: &mut crate::driver::scope::ResolveCtxMemo<'_>, item: u32| {
                let (custom_idxs, pm_list, inputs) = self.pm_derive_inputs(item, Some(memo));
                let bgen = generate_with_custom(self, item, defer_bodies, &custom_idxs);
                (pm_list, inputs, bgen)
            };
            if derives.len() >= 2 {
                self.prescan_uses();
            }
            let prepped = self.with_renames_read(|ren| {
                if derives.len() >= 2 {
                    let _span = concorde_cpu::trace::span("pm_turn: prep derive inputs (parallel)");
                    let block = if derives.len() >= 32 { 4 } else { 1 };
                    self.par_map_blocks_with(
                        derives.len(),
                        block,
                        derives.len() * 32,
                        || crate::driver::scope::ResolveCtxMemo::with_renames(ren),
                        |memo, idx| prep_one(memo, derives[idx]),
                    )
                } else {
                    let mut memo = crate::driver::scope::ResolveCtxMemo::with_renames(ren);
                    derives.iter().map(|&item| prep_one(&mut memo, item)).collect()
                }
            });
            for (slot, (&item, (pm_list, inputs, bgen))) in derives.iter().zip(prepped).enumerate() {
                builtin_gens.push(bgen);
                let u = self.pm_finish_derive(&mut p, item, pm_list, inputs, false, Some(slot));
                p.units.push(u);
            }
        }
        let lex_pool = self.pool;
        let (raw_results, mut builtins) = if p.jobs.is_empty() {
            let b = (!builtin_gens.is_empty()).then(|| lex_batched_builtins(builtin_gens, lex_pool));
            (vec![], b)
        } else if !builtin_gens.is_empty() {
            // Overlap CPU builtin-derive lexing (on `self.pool`, which `pm_expand_many` never touches) with
            // proc-macro host execution over the bridge pipes.
            let n_entries = builtin_gens.len();
            std::thread::scope(|sc| {
                let lex_h = sc.spawn(move || lex_batched_builtins(builtin_gens, lex_pool));
                let res = self.pm_expand_many(&p.jobs);
                let b = match lex_h.join() {
                    Ok(b) => b,
                    Err(_) => BatchedBuiltins {
                        bytes: vec![],
                        fs: vec![],
                        lexed: Err("builtin derive lex thread panicked".into()),
                        sym_map: vec![],
                        unknown_left: 0,
                        bi_clone: NO_NODE,
                        entries: (0..n_entries)
                            .map(|_| Some(Err("builtin derive lex thread panicked".into())))
                            .collect(),
                    },
                };
                (res, Some(b))
            })
        } else {
            (self.pm_expand_many(&p.jobs), None)
        };
        let (mut builtin_toks, mut builtin_bytes) = (0usize, 0usize);
        if let Some(b) = builtins.as_mut() {
            b.bi_clone = self.bi_clone_macro();
            if let Ok(Some(out)) = &b.lexed {
                builtin_toks = out.kind().len();
                builtin_bytes = b.bytes.len();
                self.syms.prepare(&self.src);
                let (slo, shi) = (out.sym_lo(), out.sym_hi());
                let first_dyn = FIRST_DYNAMIC as usize;
                let end_sym = out.symbol_count().min(b.sym_map.len());
                let n_dyn = end_sym.saturating_sub(first_dyn);
                if n_dyn >= 2048 && self.pool.threads() > 1 {
                    let unk_cnt = std::sync::atomic::AtomicUsize::new(0);
                    let map_ptr = crate::driver::jobs::SyncSlotPtr::new(b.sym_map.as_mut_ptr());
                    let bytes_ref = &b.bytes;
                    let syms_ref = &self.syms;
                    let src_ref = &self.src;
                    let n_chunks = n_dyn.div_ceil(256);
                    self.pool.for_each_claimed(n_chunks, 0, |c| {
                        let lo = first_dyn + c * 256;
                        let hi = (lo + 256).min(end_sym);
                        let mut local_unk = 0usize;
                        for a in lo..hi {
                            let s = &bytes_ref[slo[a] as usize..shi[a] as usize];
                            if let Some(id) = syms_ref.peek(src_ref, s) {
                                // SAFETY: chunk `c` exclusively owns `lo..hi` of `b.sym_map`.
                                unsafe { map_ptr.write(a, id) };
                            } else {
                                local_unk += 1;
                            }
                        }
                        if local_unk > 0 {
                            unk_cnt.fetch_add(local_unk, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                    b.unknown_left = unk_cnt.into_inner();
                } else {
                    let mut unk_cnt = 0usize;
                    for a in first_dyn..end_sym {
                        let s = &b.bytes[slo[a] as usize..shi[a] as usize];
                        if let Some(id) = self.syms.peek(&self.src, s) {
                            b.sym_map[a] = id;
                        } else {
                            unk_cnt += 1;
                        }
                    }
                    b.unknown_left = unk_cnt;
                }
            }
        }
        let Prep { jobs, decls, units } = p;
        let n_jobs = jobs.len();
        let jobs_toks: usize = jobs.iter().map(|j| j.input.len() + j.attr.as_ref().map_or(0, Vec::len)).sum();
        let job_nodes: Vec<u32> = jobs.iter().map(|j| j.node).collect();
        // Release all proc-macro input `Vec<PmTok>` streams immediately after `pm_expand_many` returns, reclaiming
        // hundreds of MB on giant workspaces before `pm_stage_outputs` and `toks`/`src.ext` reserve memory.
        Expander::drop_pm_jobs_par(self.pool, jobs, jobs_toks);
        let mut results: Vec<Option<Result<PmOut, String>>> = raw_results.into_iter().map(Some).collect();
        if results.len() != n_jobs {
            results = (0..n_jobs).map(|_| Some(Err("proc-macro host: outputs missing".into()))).collect();
        }
        let staged = self.pm_stage_outputs(&job_nodes, &mut results);
        let (total_pm_toks, total_pm_bytes) = if !staged.is_empty() {
            let mut nt = 0usize;
            let mut nb = 0usize;
            for s in &staged {
                if let Some(Ok(st)) = s.as_ref() {
                    nt += st.toks.len();
                    nb += st.ext_bytes.len() + st.new_sym_buf.len();
                }
            }
            (nt, nb)
        } else {
            let nt: usize = results
                .iter()
                .filter_map(|r| r.as_ref()?.as_ref().ok()?.tokens.as_ref().ok())
                .map(Vec::len)
                .sum();
            (nt, nt.saturating_mul(6))
        };
        // Pre-staged outputs already split multi-char ops / negative literals, so only pad un-staged raw counts.
        let add_toks = builtin_toks + total_pm_toks + if staged.is_empty() { total_pm_toks / 8 } else { 0 };
        let add_bytes = builtin_bytes + total_pm_bytes;
        if add_toks > 0 {
            self.toks.reserve(add_toks);
        }
        if add_bytes > 0 {
            self.src.ext.reserve(add_bytes);
        }
        let mut done = Done { job_nodes, decls, results, builtins, staged };
        let mut batch = BatchCommit { base_tok: self.toks.len(), ..Default::default() };
        for u in units {
            self.pm_apply(u, &mut done, &mut batch, outs, st);
        }
        self.flush_pm_commits(&mut batch, done.builtins.as_ref());
        // Free remaining staged commit buffers and builtin lex output on a tracked background thread.
        if (total_pm_toks + builtin_toks) >= 8192 && !concorde_cpu::is_beside() {
            self.push_bg_drop(std::thread::spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                drop((done, batch));
            }));
        }
    }

    /// Whether the turn has a `macro_rules!` attribute or derive (on an item an attribute waits for, or among the
    /// derives of `derives`, or of the items with an attribute).
    fn pm_turn_has_rules(&self, derives: &[u32]) -> bool {
        if self.attr_rule_names.is_empty() && self.derive_rule_names.is_empty() {
            return false;
        }
        let rules = |ex: &Expander, item: u32| {
            ex.custom_derives_of(item as usize).iter().any(|c| matches!(c.1, Custom::Rules(_)))
        };
        derives.iter().any(|&i| rules(self, i))
            || self.attr_pending.iter().any(|&i| {
                self.dead[i as usize] == 0
                    && (matches!(self.attr_macro_of(i as usize), Some((_, Custom::Rules(_), _))) || rules(self, i))
            })
    }

    /// `expand_attrs` on the proc-macro turn, prepared: each item's derives before its attribute, then the attribute.
    /// Read-only attribute resolution and input token conversion run in parallel across `self.pool` for batches >= 8,
    /// while hygiene contexts and `dead` marks are committed serially in exact sorted node order.
    fn pm_prep_attrs(&mut self, p: &mut Prep) {
        if self.attr_pending.is_empty() {
            return;
        }
        let mut items = std::mem::take(&mut self.attr_pending);
        self.pm_invalidate_held_cache();
        items.sort_unstable();
        items.dedup();
        self.prescan_uses();
        let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
        enum AttrPrep {
            Skip,
            Keep,
            Ready {
                attr: u32,
                m: u32,
                content: (usize, usize),
                before: Vec<u32>,
                stmts: bool,
                pre: Option<(PmDecl, Vec<PmTok>, Vec<PmTok>)>,
            },
        }
        let prep_one = |memo: &mut crate::driver::scope::ResolveCtxMemo<'_>, item: u32| -> AttrPrep {
            let n = item as usize;
            if self.dead[n] != 0 || self.exp_of.contains_key(&item) {
                return AttrPrep::Skip;
            }
            if held_from != u16::MAX && self.crate_of(item) >= held_from {
                return AttrPrep::Keep;
            }
            let Some((attr, Custom::Pm(m), content)) = self.attr_macro_of_with(n, Some(memo)) else {
                return AttrPrep::Keep;
            };
            let before = self.derives_before(n, attr);
            let stmts = self.stmt_position(n);
            let pre = if before.is_empty()
                && let Some(d) = self.pm_decl(m)
            {
                let attr_toks = self.pm_attr_args(content.0, content.1);
                let pieces = self.pm_configured(n, false, attr);
                let input = self.pm_tokens(&pieces);
                Some((d, attr_toks, input))
            } else {
                None
            };
            AttrPrep::Ready { attr, m, content, before, stmts, pre }
        };
        let prepped: Vec<AttrPrep> = self.with_renames_read(|ren| {
            if items.len() >= 2 {
                let _span = concorde_cpu::trace::span("pm_turn: prep attr inputs (parallel)");
                let block = if items.len() >= 32 { 4 } else { 1 };
                self.par_map_blocks_with(
                    items.len(),
                    block,
                    items.len() * 32,
                    || crate::driver::scope::ResolveCtxMemo::with_renames(ren),
                    |memo, idx| prep_one(memo, items[idx]),
                )
            } else {
                let mut memo = crate::driver::scope::ResolveCtxMemo::with_renames(ren);
                items.iter().map(|&item| prep_one(&mut memo, item)).collect()
            }
        });
        for (item, ap) in items.into_iter().zip(prepped) {
            let n = item as usize;
            // Re-check `dead[n]` because an earlier item in this batch may have consumed `item` as a descendant.
            if self.dead[n] != 0 || self.exp_of.contains_key(&item) {
                continue;
            }
            match ap {
                AttrPrep::Skip => {}
                AttrPrep::Keep => self.attr_pending.push(item),
                AttrPrep::Ready { attr, m, content, before, stmts, pre } => {
                    let derives = (!before.is_empty()).then(|| {
                        self.record_derive_helpers(item);
                        let dead = self.dead[n..self.arena.end(n)].to_vec();
                        let u = self.pm_prep_derive(p, item, true);
                        for &d in &before {
                            let end = self.arena.end(d as usize);
                            self.dead[d as usize..end].fill(1);
                        }
                        (Box::new(u), dead)
                    });
                    let (step, mixed) = if derives.is_none()
                        && let Some((d, attr_toks, input)) = pre
                    {
                        let g = self.pm_begin(m, content.0 as u32, content.1 as u32);
                        let end = self.arena.end(n);
                        self.dead[n + 1..end].fill(1);
                        let job = PmJob { index: d.index, globals: g, attr: Some(attr_toks), input, node: item };
                        (p.job(d, job), g[2].ctx)
                    } else {
                        self.pm_prep_attr(p, item, attr, m, content)
                    };
                    p.units.push(Unit::Attr { item, m, derives, step, mixed, stmts });
                }
            }
        }
    }

    /// `pm_attr`, prepared: the job and the expansion's mixed-site context.
    fn pm_prep_attr(&mut self, p: &mut Prep, item: u32, attr: u32, m: u32, (lo, hi): (usize, usize)) -> (Step, u32) {
        let n = item as usize;
        let Some(d) = self.pm_decl(m) else { return (Step::Failed("not a proc macro".into()), 0) };
        let g = self.pm_begin(m, lo as u32, hi as u32);
        let attr_toks = self.pm_attr_args(lo, hi);
        let pieces = self.pm_configured(n, false, attr);
        let input = self.pm_tokens(&pieces);
        // The item is consumed: nothing inside it is expanded any more.
        let end = self.arena.end(n);
        self.dead[n + 1..end].fill(1);
        let job = PmJob { index: d.index, globals: g, attr: Some(attr_toks), input, node: item };
        (p.job(d, job), g[2].ctx)
    }

    /// `pm_bang`, prepared (using a pre-converted input token stream when provided).
    fn pm_prep_bang_with(
        &mut self,
        p: &mut Prep,
        node: u32,
        m: u32,
        call: &Call,
        pre_input: Option<Vec<PmTok>>,
    ) -> Step {
        let Some(d) = self.pm_decl(m) else { return Step::Failed("not a proc macro".into()) };
        let g = self.pm_begin(m, call.path_tok, call.args.1 as u32);
        if d.kind != BANG {
            return Step::Failed(format!("`{}` is not a function-like proc macro", d.name));
        }
        let input = pre_input.unwrap_or_else(|| self.pm_tokens(&[input::Piece::Run(call.args.0, call.args.1)]));
        let index = d.index;
        p.job(d, PmJob { index, globals: g, attr: None, input, node })
    }

    /// Collects custom derive indices, proc-macro derive targets, and their cloned configured input token streams.
    fn pm_derive_inputs(
        &self,
        item: u32,
        memo: Option<&mut crate::driver::scope::ResolveCtxMemo<'_>>,
    ) -> (Vec<u32>, Vec<(u32, u32)>, Vec<Vec<PmTok>>) {
        let customs = self.custom_derives_of_with(item as usize, memo);
        let mut custom_idxs = Vec::with_capacity(customs.len());
        let mut pm_list = Vec::with_capacity(customs.len());
        for (k, c, path_tok) in customs {
            custom_idxs.push(k);
            if let Custom::Pm(m) = c {
                pm_list.push((m, path_tok));
            }
        }
        let inputs = if pm_list.is_empty() {
            vec![]
        } else {
            let pieces = self.pm_configured(item as usize, true, NO_NODE);
            let base = self.pm_tokens(&pieces);
            let mut v = Vec::with_capacity(pm_list.len());
            for _ in 1..pm_list.len() {
                v.push(base.clone());
            }
            v.push(base);
            v
        };
        (custom_idxs, pm_list, inputs)
    }

    /// `custom_derives` of one item, prepared: its proc-macro derives' jobs, in list order.
    fn pm_prep_derive(&mut self, p: &mut Prep, item: u32, eager: bool) -> Unit {
        let (_, pm_list, inputs) = self.pm_derive_inputs(item, None);
        self.pm_finish_derive(p, item, pm_list, inputs, eager, None)
    }

    /// Allocates hygiene contexts sequentially in exact derive order for an item whose `pm_list` and per-derive
    /// `inputs` were already prepared (in parallel for batched turns).
    fn pm_finish_derive(
        &mut self,
        p: &mut Prep,
        item: u32,
        pm_list: Vec<(u32, u32)>,
        inputs: Vec<Vec<PmTok>>,
        eager: bool,
        builtin: Option<usize>,
    ) -> Unit {
        let mut steps = Vec::with_capacity(pm_list.len());
        for ((m, path_tok), input) in pm_list.into_iter().zip(inputs) {
            let Some(d) = self.pm_decl(m) else {
                steps.push(Step::Failed("not a proc macro".into()));
                continue;
            };
            let g = self.pm_begin(m, path_tok, path_tok);
            let index = d.index;
            steps.push(p.job(d, PmJob { index, globals: g, attr: None, input, node: item }));
        }
        Unit::Derive { item, steps, eager, builtin }
    }

    /// Queues one pre-lexed builtin derive from `BatchedBuiltins` into `batch` in exact `derives_on_cpu` order
    /// (interning any brand-new symbols and recording deferred body offsets now; bulk token/source writes run in
    /// parallel during [`Self::flush_pm_commits`]).
    fn pm_apply_builtin(
        &mut self,
        item: u32,
        slot: usize,
        batched: &mut BatchedBuiltins,
        batch: &mut BatchCommit,
    ) -> (Out, bool) {
        let at = batch.tok_len() as u32;
        let empty = |ctx| Out::new(at, at, item, NO_NODE, 0, ctx, (0, 0));
        let Some(entry) = batched.entries[slot].take() else { return (empty(0), true) };
        match entry {
            Ok(None) => (empty(0), true),
            Err(msg) => {
                self.diags.push(Diag { node: item, msg });
                (empty(0), false)
            }
            Ok(Some(BatchedBuiltinEntry { lex_idx, rel_defers, lex_crate_sym })) => {
                let call_tok = self.arena.tok_lo[item as usize];
                let call_ctx = self.toks.ctx[call_tok as usize];
                let ctx =
                    self.hyg.begin(batched.bi_clone, crate::hygiene::TRANSP_SEMI, &[0], call_tok, call_ctx).1;
                let Some(j) = lex_idx else { return (empty(ctx), true) };
                let out = match &batched.lexed {
                    Ok(Some(out)) => out,
                    Ok(None) => return (empty(ctx), true),
                    Err(msg) => {
                        self.diags.push(Diag { node: item, msg: msg.clone() });
                        return (empty(0), false);
                    }
                };
                let (b0, b1) = (batched.fs[j] as usize, batched.fs[j + 1] as usize);
                let (t0, t1) = (out.file_token_start[j] as usize, out.file_token_start[j + 1] as usize);
                let count = t1 - t0;
                let lo = batch.tok_len();
                // Skip scanning builtin derive tokens on the main thread once every dynamic symbol is resolved in
                // `batched.sym_map` (typically after the first item on turn 1, and immediately on later turns).
                if batched.unknown_left > 0 {
                    let (okind, oaux) = (out.kind(), out.aux());
                    let (osym_lo, osym_hi) = (out.sym_lo(), out.sym_hi());
                    for off in 0..count {
                        let q = t0 + off;
                        let kd = okind[q];
                        let raw_a = oaux[q];
                        if crate::tok::Toks::is_sym(kd, raw_a)
                            && (raw_a as usize) < batched.sym_map.len()
                            && batched.sym_map[raw_a as usize] == NO_NODE
                        {
                            let s = &batched.bytes[osym_lo[raw_a as usize] as usize..osym_hi[raw_a as usize] as usize];
                            let id = self.syms.intern(&mut self.src, s);
                            batched.sym_map[raw_a as usize] = id;
                            batched.unknown_left = batched.unknown_left.saturating_sub(1);
                            if batched.unknown_left == 0 {
                                break;
                            }
                        }
                    }
                }
                let derive_defers: Vec<(u32, u32)> =
                    rel_defers.into_iter().map(|(rel, bi)| (lo as u32 + rel, bi)).collect();
                let edition = self.crates[self.crate_of(item) as usize].edition;
                let tok_off = batch.tok_rel;
                let ext_off = batch.ext_rel;
                batch.tok_rel += count;
                batch.ext_rel += b1 - b0;
                batch.commits.push(PmCommit::Builtin {
                    tok_off,
                    ext_off,
                    count,
                    b0,
                    b1,
                    t0,
                    fs_start: batched.fs[j],
                    ctx,
                    edition,
                    lex_crate_sym,
                });
                let hi = lo + count;
                let mut o = Out::new(lo as u32, hi as u32, item, NO_NODE, 0, ctx, (0, 0));
                o.derive_defers = derive_defers;
                (o, true)
            }
        }
    }

    /// Writes all queued [`PmCommit`] entries (`StagedPmOut` + `BatchedBuiltins`) into `self.src.ext` and `self.toks`
    /// in one parallel pass across `self.pool`, keeping `ext_pos` coalescing and token/byte layouts 100% deterministic.
    fn flush_pm_commits(&mut self, batch: &mut BatchCommit, builtins: Option<&BatchedBuiltins>) {
        if batch.commits.is_empty() {
            batch.base_tok = self.toks.len();
            batch.tok_rel = 0;
            batch.ext_rel = 0;
            return;
        }
        let _span = concorde_cpu::trace::span("pm_turn: commit staged outputs (parallel)");
        let base_tok = self.toks.len();
        debug_assert_eq!(base_tok, batch.base_tok);
        let base_ext = self.src.ext.len();
        let total_tok = batch.tok_rel;
        let total_ext = batch.ext_rel;
        let mut commits = std::mem::take(&mut batch.commits);
        if let Some(pm) = self.pm.as_mut() {
            let total_pos: usize = commits
                .iter()
                .map(|c| match c {
                    PmCommit::Staged { ext_pos, .. } => ext_pos.len(),
                    PmCommit::Builtin { .. } => 0,
                })
                .sum();
            if total_pos > 0 {
                pm.ext_pos.reserve(total_pos);
                for c in &mut commits {
                    if let PmCommit::Staged { staged, ext_off, ext_pos, .. } = c
                        && !ext_pos.is_empty()
                    {
                        let shift =
                            (crate::tok::EXT_BASE as usize + base_ext + *ext_off).wrapping_sub(staged.local_base as usize) as u32;
                        let mut iter = ext_pos.drain(..);
                        if let Some((mut lo, mut hi, sp)) = iter.next() {
                            lo = lo.wrapping_add(shift);
                            hi = hi.wrapping_add(shift);
                            if let Some(last) = pm.ext_pos.last_mut()
                                && last.2 == sp
                                && lo <= last.1 + 1
                            {
                                last.1 = hi;
                            } else {
                                pm.ext_pos.push((lo, hi, sp));
                            }
                            if shift == 0 {
                                pm.ext_pos.extend(iter);
                            } else {
                                pm.ext_pos
                                    .extend(iter.map(|(a, b, sp)| (a.wrapping_add(shift), b.wrapping_add(shift), sp)));
                            }
                        }
                    }
                }
            }
        }
        let pool = self.pool;
        self.src.ext.reserve(total_ext);
        // SAFETY: `total_ext` bytes were reserved past `base_ext`; workers write strictly disjoint `[ext_off, ext_off + len)`.
        let ext_dst = concorde_cpu::RawSlice::new(unsafe { self.src.ext.as_mut_ptr().add(base_ext) }, total_ext);
        let cols = crate::plan::Cols::spare(&mut self.toks, total_tok);
        let n_commits = commits.len();
        let weight = (total_tok / 256).max(n_commits);
        // Schedule heaviest proc-macro/builtin commits first so mega-derives (`TyEncodable`, `HashStable`) never
        // tail-straggle on one core at the end of `flush_pm_commits`.
        let order: Option<Vec<usize>> = if n_commits >= 16 && weight >= 64 {
            let mut v: Vec<usize> = (0..n_commits).collect();
            v.sort_unstable_by_key(|&ci| {
                let len = match &commits[ci] {
                    PmCommit::Staged { staged, .. } => staged.toks.len(),
                    PmCommit::Builtin { count, .. } => *count,
                };
                std::cmp::Reverse(len)
            });
            Some(v)
        } else {
            None
        };
        // Move each `PmCommit` into an `Option` slot so workers drop each `StagedPmOut` (tokens + `ext_bytes`) in
        // parallel on the worker core the instant its copy completes, eliminating `BatchCommit::trash` peak RSS.
        let mut commit_slots: Vec<Option<PmCommit>> = commits.into_iter().map(Some).collect();
        let slots_ptr = crate::driver::jobs::SyncSlotPtr::new(commit_slots.as_mut_ptr());
        Self::par_each_on(pool, n_commits, weight, |k| {
            let ci = order.as_ref().map_or(k, |v| v[k]);
            // SAFETY: `order` (or identity `k`) visits each index in `0..n_commits` strictly once across workers.
            let commit = unsafe { (*slots_ptr.get_mut(ci)).take().expect("commit claimed once") };
            match commit {
                PmCommit::Staged { staged, tok_off, ext_off, .. } => {
                    let n = staged.toks.len();
                    let ext_len = staged.ext_bytes.len();
                    let local_base = staged.local_base;
                    let shift =
                        (crate::tok::EXT_BASE as usize + base_ext + ext_off).wrapping_sub(local_base as usize) as u32;
                    // SAFETY: each commit owns disjoint `[tok_off, tok_off + n)` and `[ext_off, ext_off + ext_len)`.
                    unsafe {
                        if ext_len > 0 {
                            ext_dst.slice_mut(ext_off, ext_off + ext_len).copy_from_slice(&staged.ext_bytes);
                        }
                        if n > 0 {
                            let (lo_t, hi_t) = (tok_off, tok_off + n);
                            cols.kind.slice_mut(lo_t, hi_t).copy_from_slice(&staged.toks.kind);
                            cols.flags.slice_mut(lo_t, hi_t).copy_from_slice(&staged.toks.flags);
                            cols.aux.slice_mut(lo_t, hi_t).copy_from_slice(&staged.toks.aux);
                            cols.ctx.slice_mut(lo_t, hi_t).copy_from_slice(&staged.toks.ctx);
                            if shift == 0 || ext_len == 0 {
                                debug_assert_eq!(staged.toks.lo.prefix_len(), 0);
                                debug_assert_eq!(staged.toks.hi.prefix_len(), 0);
                                cols.lo.slice_mut(lo_t, hi_t).copy_from_slice(staged.toks.lo.tail());
                                cols.hi.slice_mut(lo_t, hi_t).copy_from_slice(staged.toks.hi.tail());
                            } else {
                                let dlo = cols.lo.slice_mut(lo_t, hi_t);
                                let dhi = cols.hi.slice_mut(lo_t, hi_t);
                                let slo = &staged.toks.lo;
                                let shi = &staged.toks.hi;
                                for i in 0..n {
                                    let lo = slo[i];
                                    let adj = if lo >= local_base { shift } else { 0 };
                                    dlo[i] = lo.wrapping_add(adj);
                                    dhi[i] = shi[i].wrapping_add(adj);
                                }
                            }
                        }
                    }
                    drop(staged);
                }
                PmCommit::Builtin { tok_off, ext_off, count, b0, b1, t0, fs_start, ctx, edition, lex_crate_sym } => {
                    let batched = builtins.expect("BatchedBuiltins present for Builtin commit");
                    let out = match &batched.lexed {
                        Ok(Some(o)) => o,
                        _ => unreachable!("Builtin commit created from Ok(Some(out))"),
                    };
                    let ext_len = b1 - b0;
                    let shift =
                        (crate::tok::EXT_BASE as usize + base_ext + ext_off).wrapping_sub(fs_start as usize) as u32;
                    let (okind, oflags, olo, ohi, oaux) = (out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
                    // SAFETY: each commit owns disjoint `[tok_off, tok_off + count)` and `[ext_off, ext_off + ext_len)`.
                    unsafe {
                        if ext_len > 0 {
                            ext_dst.slice_mut(ext_off, ext_off + ext_len).copy_from_slice(&batched.bytes[b0..b1]);
                        }
                        if count > 0 {
                            let (lo_t, hi_t) = (tok_off, tok_off + count);
                            let dk = cols.kind.slice_mut(lo_t, hi_t);
                            let df = cols.flags.slice_mut(lo_t, hi_t);
                            let dl = cols.lo.slice_mut(lo_t, hi_t);
                            let dh = cols.hi.slice_mut(lo_t, hi_t);
                            let da = cols.aux.slice_mut(lo_t, hi_t);
                            let dc = cols.ctx.slice_mut(lo_t, hi_t);
                            dk.copy_from_slice(&okind[t0..t0 + count]);
                            df.copy_from_slice(&oflags[t0..t0 + count]);
                            dc.fill(ctx);
                            for off in 0..count {
                                let q = t0 + off;
                                let kd = okind[q];
                                let raw_a = oaux[q];
                                dl[off] = olo[q].wrapping_add(shift);
                                dh[off] = ohi[q].wrapping_add(shift);
                                da[off] = if crate::tok::Toks::is_sym(kd, raw_a) {
                                    if kd == kind::IDENT && Some(raw_a) == lex_crate_sym {
                                        DOLLAR_CRATE
                                    } else if (raw_a as usize) < batched.sym_map.len() {
                                        batched.sym_map[raw_a as usize]
                                    } else {
                                        raw_a
                                    }
                                } else {
                                    raw_a
                                };
                            }
                            concorde_lex::mark_edition(dk, df, da, edition);
                        }
                    }
                }
            }
        });
        // SAFETY: every byte in `base_ext..base_ext + total_ext` and token in `base_tok..base_tok + total_tok` was written.
        unsafe {
            self.src.ext.set_len(base_ext + total_ext);
            self.toks.set_len(base_tok + total_tok);
        }
        batch.base_tok = self.toks.len();
        batch.tok_rel = 0;
        batch.ext_rel = 0;
    }

    /// One expansion of the turn, made: its output appended, its `Out` recorded.
    fn pm_apply(
        &mut self,
        u: Unit,
        done: &mut Done,
        batch: &mut BatchCommit,
        outs: &mut Vec<Out>,
        st: &mut RoundStats,
    ) {
        match u {
            Unit::Derive { item, steps, eager, builtin } => {
                let (mut o, mut ok) = if let (Some(slot), Some(batched)) = (builtin, done.builtins.as_mut()) {
                    self.pm_apply_builtin(item, slot, batched, batch)
                } else {
                    self.flush_pm_commits(batch, done.builtins.as_ref());
                    let defer = self.opts.defer_bodies;
                    self.opts.defer_bodies = defer && !eager;
                    let before = outs.len();
                    let failed = self.derives_on_cpu(&[item], outs);
                    self.opts.defer_bodies = defer;
                    let o = if outs.len() > before {
                        outs.pop().unwrap()
                    } else {
                        let at = self.toks.len() as u32;
                        Out::new(at, at, item, NO_NODE, 0, 0, (0, 0))
                    };
                    batch.base_tok = self.toks.len();
                    (o, failed == 0)
                };
                for s in steps {
                    match self.pm_output(s, done, batch) {
                        Ok(_) => st.derives += 1,
                        Err(msg) => {
                            self.diags.push(Diag { node: item, msg });
                            ok = false;
                        }
                    }
                }
                o.hi = batch.tok_len() as u32;
                o.stmts = self.stmt_position(item as usize);
                if !ok {
                    st.failed += 1;
                }
                outs.push(o);
            }
            Unit::Attr { item, m, derives, step, mixed, stmts } => {
                let derived = derives.and_then(|(u, mut dead)| {
                    // The derives see the item as they would have before the turn marked it.
                    let n = item as usize;
                    let end = n + dead.len();
                    self.dead[n..end].swap_with_slice(&mut dead);
                    let before = outs.len();
                    self.pm_apply(*u, done, batch, outs, st);
                    self.dead[n..end].swap_with_slice(&mut dead);
                    (outs.len() > before).then(|| outs.pop()).flatten()
                });
                match self.pm_output(step, done, batch) {
                    Ok((lo, hi)) => {
                        let mut o = Out::new(lo as u32, hi as u32, item, m, 0, mixed, (0, 0));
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
            Unit::Bang { node, m, args, step } => match self.pm_output(step, done, batch) {
                Ok((lo, hi)) => {
                    outs.push(Out::new(lo as u32, hi as u32, node, m, 0, 0, args));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.diags.push(Diag { node: node, msg });
                    st.failed += 1;
                }
            },
        }
    }

    /// A step's output queued into `batch` (or appended directly when un-staged): its token range.
    fn pm_output(&mut self, s: Step, done: &mut Done, batch: &mut BatchCommit) -> Result<(usize, usize), String> {
        let j = match s {
            Step::Job(j) => j,
            Step::Failed(msg) => return Err(msg),
        };
        let node = done.job_nodes[j];
        if let Some(res) = done.staged.get_mut(j).and_then(Option::take) {
            let out_ref =
                done.results[j].as_ref().ok_or_else(|| "proc-macro host: an output taken twice".to_string())?;
            self.pm_received_ref(node, &done.decls[j], out_ref)?;
            let mut st = res?;
            st.resolve_new_syms(&mut self.syms, &mut self.src);
            let start = batch.tok_len();
            let n = st.toks.len();
            let ext_len = st.ext_bytes.len();
            let ext_pos = std::mem::take(&mut st.ext_pos);
            let tok_off = batch.tok_rel;
            let ext_off = batch.ext_rel;
            batch.tok_rel += n;
            batch.ext_rel += ext_len;
            batch.commits.push(PmCommit::Staged { staged: st, tok_off, ext_off, ext_pos });
            return Ok((start, start + n));
        }
        self.flush_pm_commits(batch, done.builtins.as_ref());
        let out = done.results[j].take().unwrap_or_else(|| Err("proc-macro host: an output taken twice".into()));
        let toks = self.pm_received(node, &done.decls[j], out)?;
        let range = self.pm_append(&toks, self.crate_of(node))?;
        batch.base_tok = self.toks.len();
        Ok(range)
    }
}

/// Lexes all non-empty builtin derive texts of a `pm_turn` in one single `CpuLexer` call on `pool` (independent of
/// `&Expander` and `PmHost::expand_many`, so it overlaps with host IPC without leaking a static `CpuLexer` pool).
fn lex_batched_builtins(
    builtin_gens: Vec<Result<Option<Gen>, String>>,
    pool: &'static concorde_cpu::Pool,
) -> BatchedBuiltins {
    let _span = concorde_cpu::trace::span("pm_turn: lex batched builtin derives");
    let total: usize =
        builtin_gens.iter().filter_map(|r| r.as_ref().ok().and_then(|o| o.as_ref())).map(|g| g.text.len()).sum();
    let mut bytes = Vec::with_capacity(total);
    let mut fs = vec![0u32];
    let mut raw_entries: Vec<
        Result<Option<(Option<usize>, Vec<u32>, std::borrow::Cow<'static, str>, std::borrow::Cow<'static, str>)>, String>,
    > = Vec::with_capacity(builtin_gens.len());
    for gen_res in builtin_gens {
        match gen_res {
            Ok(Some(Gen { text, bodies, crate_marker, body_marker })) => {
                if text.is_empty() {
                    raw_entries.push(Ok(Some((None, bodies, crate_marker, body_marker))));
                } else {
                    let lex_idx = fs.len() - 1;
                    bytes.extend_from_slice(text.as_bytes());
                    fs.push(bytes.len() as u32);
                    raw_entries.push(Ok(Some((Some(lex_idx), bodies, crate_marker, body_marker))));
                }
            }
            Ok(None) => raw_entries.push(Ok(None)),
            Err(e) => raw_entries.push(Err(e)),
        }
    }
    let (lexed, sym_map, default_crate_sym, default_body_sym, custom_syms) = if bytes.is_empty() {
        (Ok(None), vec![], None, None, concorde_cpu::FxMap::default())
    } else {
        // Generated builtin derive impls are punctuation-dense (>0.33 tokens/byte vs normal Rust's ~0.25); size token
        // capacity at `bytes.len() / 2` so `lex_blocking_on` finishes in 1 pass without overflowing and re-lexing.
        let mut limits = concorde_lex::LexLimits::for_source(bytes.len());
        limits.token_capacity = (bytes.len() / 2).max(4096);
        let lex_res = if bytes.len() < 16_384 || pool.threads() <= 1 {
            concorde_lex::cpu::CpuLexer::new(1).lex_blocking_with(&bytes, &fs, limits)
        } else {
            concorde_lex::cpu::CpuLexer::lex_blocking_on(pool, &bytes, &fs, limits)
        };
        match lex_res {
            Ok(out) => {
                let n_syms = out.symbol_count();
                let first_dyn = FIRST_DYNAMIC as usize;
                let mut sym_map = vec![NO_NODE; n_syms];
                for (i, slot) in sym_map.iter_mut().enumerate().take(first_dyn.min(n_syms)) {
                    *slot = i as u32;
                }
                let mut custom_need: concorde_cpu::FxMap<String, Option<u32>> = concorde_cpu::FxMap::default();
                for e in &raw_entries {
                    if let Ok(Some((_, _, cm, bm))) = e {
                        if cm != crate::derive::DEFAULT_CRATE_MARKER {
                            custom_need.entry(cm.to_string()).or_insert(None);
                        }
                        if bm != crate::derive::DEFAULT_BODY_MARKER {
                            custom_need.entry(bm.to_string()).or_insert(None);
                        }
                    }
                }
                let (slo, shi) = (out.sym_lo(), out.sym_hi());
                let mut lex_crate_sym = None;
                let mut lex_body_sym = None;
                for a in first_dyn..n_syms {
                    let s = &bytes[slo[a] as usize..shi[a] as usize];
                    if s == crate::derive::DEFAULT_CRATE_MARKER.as_bytes() {
                        lex_crate_sym = Some(a as u32);
                    } else if s == crate::derive::DEFAULT_BODY_MARKER.as_bytes() {
                        lex_body_sym = Some(a as u32);
                    } else if !custom_need.is_empty()
                        && let Ok(st) = std::str::from_utf8(s)
                        && let Some(slot) = custom_need.get_mut(st)
                    {
                        *slot = Some(a as u32);
                    }
                }
                (Ok(Some(out)), sym_map, lex_crate_sym, lex_body_sym, custom_need)
            }
            Err(e) => (Err(e), vec![], None, None, concorde_cpu::FxMap::default()),
        }
    };
    let lex_out = lexed.as_ref().ok().and_then(Option::as_ref);
    let entries = raw_entries
        .into_iter()
        .map(|r| {
            Some(r.map(|o| {
                o.map(|(lex_idx, bodies, cm, bm)| {
                    let lex_crate_sym = if cm == crate::derive::DEFAULT_CRATE_MARKER {
                        default_crate_sym
                    } else {
                        custom_syms.get(cm.as_ref()).copied().flatten()
                    };
                    let lex_body_sym = if bm == crate::derive::DEFAULT_BODY_MARKER {
                        default_body_sym
                    } else {
                        custom_syms.get(bm.as_ref()).copied().flatten()
                    };
                    let mut rel_defers = Vec::with_capacity(bodies.len());
                    if let (Some(j), Some(out), Some(body_sym)) = (lex_idx, lex_out, lex_body_sym)
                        && !bodies.is_empty()
                    {
                        let (t0, t1) = (out.file_token_start[j] as usize, out.file_token_start[j + 1] as usize);
                        let count = t1 - t0;
                        let (okind, oaux) = (out.kind(), out.aux());
                        let mut body_k = 0usize;
                        for off in 1..count.saturating_sub(1) {
                            let q = t0 + off;
                            if oaux[q] == body_sym
                                && okind[q] == kind::IDENT
                                && okind[q - 1] == kind::OPEN_BRACE
                                && okind[q + 1] == kind::CLOSE_BRACE
                                && body_k < bodies.len()
                            {
                                rel_defers.push((off as u32 - 1, bodies[body_k]));
                                body_k += 1;
                            }
                        }
                        debug_assert_eq!(body_k, bodies.len());
                    }
                    BatchedBuiltinEntry { lex_idx, rel_defers, lex_crate_sym }
                })
            }))
        })
        .collect();
    BatchedBuiltins { bytes, fs, lexed, sym_map, unknown_left: 0, bi_clone: NO_NODE, entries }
}

/// What the host made of the turn's jobs, taken as the expansions are made.
struct Done {
    job_nodes: Vec<u32>,
    decls: Vec<PmDecl>,
    results: Vec<Option<Result<PmOut, String>>>,
    builtins: Option<BatchedBuiltins>,
    staged: Vec<Option<Result<output::StagedPmOut, String>>>,
}

/// Deferred bulk write of one pre-staged proc-macro output or pre-lexed builtin derive into `self.{src.ext, toks}`.
enum PmCommit {
    Staged {
        staged: output::StagedPmOut,
        tok_off: usize,
        ext_off: usize,
        ext_pos: Vec<(u32, u32, PmSpan)>,
    },
    Builtin {
        tok_off: usize,
        ext_off: usize,
        count: usize,
        b0: usize,
        b1: usize,
        t0: usize,
        fs_start: u32,
        ctx: u32,
        edition: u16,
        lex_crate_sym: Option<u32>,
    },
}

/// Pending parallel commit batch for one `pm_turn`.
#[derive(Default)]
struct BatchCommit {
    base_tok: usize,
    tok_rel: usize,
    ext_rel: usize,
    commits: Vec<PmCommit>,
}

impl BatchCommit {
    #[inline]
    fn tok_len(&self) -> usize {
        self.base_tok + self.tok_rel
    }
}
