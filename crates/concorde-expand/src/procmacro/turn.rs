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
use crate::tok::{DOLLAR_CRATE, NO_SYM, kind};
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

/// Pre-generated and single-call-lexed builtin derives for all top-level `Unit::Derive` items of one `pm_turn`.
struct BatchedBuiltins {
    bytes: Vec<u8>,
    fs: Vec<u32>,
    lexed: Result<Option<CpuLexOutput>, String>,
    sym_map: Vec<u32>,
    lex_crate_sym: Option<u32>,
    lex_body_sym: Option<u32>,
    bi_clone: u32,
    entries: Vec<Option<Result<Option<(Option<usize>, Vec<u32>)>, String>>>,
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
        if calls.len() >= 16 {
            let _span = concorde_cpu::trace::span("pm_turn: prep bang inputs (parallel)");
            const BLOCK: usize = 8;
            let n = calls.len();
            let mut inputs: Vec<Option<Vec<PmTok>>> = (0..n).map(|_| None).collect();
            let slot_ptr = crate::driver::jobs::SyncSlotPtr::new(inputs.as_mut_ptr());
            let n_blocks = n.div_ceil(BLOCK);
            let this: &Expander = &*self;
            this.par_each(n_blocks, n * 4, |b| {
                let lo = b * BLOCK;
                let hi = (lo + BLOCK).min(n);
                for idx in lo..hi {
                    let (_, m, ref call) = calls[idx];
                    let v = this
                        .pm_decl_ref(m)
                        .is_some_and(|d| d.kind == BANG)
                        .then(|| this.pm_tokens(&[input::Piece::Run(call.args.0, call.args.1)]));
                    // SAFETY: block `b` exclusively owns `lo..hi` in `inputs`.
                    unsafe { slot_ptr.write(idx, v) };
                }
            });
            for ((node, m, call), input) in calls.iter().zip(inputs) {
                let step = self.pm_prep_bang_with(&mut p, *node, *m, call, input);
                p.units.push(Unit::Bang { node: *node, m: *m, args: (call.args.0 as u32, call.args.1 as u32), step });
            }
        } else {
            for (node, m, call) in calls {
                let step = self.pm_prep_bang(&mut p, *node, *m, call);
                p.units.push(Unit::Bang { node: *node, m: *m, args: (call.args.0 as u32, call.args.1 as u32), step });
            }
        }
        let defer_bodies = self.opts.defer_bodies;
        let mut builtin_gens: Vec<Result<Option<Gen>, String>> = Vec::with_capacity(derives.len());
        if derives.len() >= 4 {
            let _span = concorde_cpu::trace::span("pm_turn: prep derive inputs (parallel)");
            self.prescan_uses();
            const BLOCK: usize = 4;
            let n = derives.len();
            type DerivePrep = (Vec<(u32, u32)>, Vec<Vec<PmTok>>, Result<Option<Gen>, String>);
            let mut prepped: Vec<DerivePrep> = (0..n).map(|_| (vec![], vec![], Ok(None))).collect();
            let slot_ptr = crate::driver::jobs::SyncSlotPtr::new(prepped.as_mut_ptr());
            let n_blocks = n.div_ceil(BLOCK);
            let this: &Expander = &*self;
            this.par_each(n_blocks, n * 16, |b| {
                let lo = b * BLOCK;
                let hi = (lo + BLOCK).min(n);
                let mut memo = crate::driver::scope::ResolveCtxMemo::default();
                for idx in lo..hi {
                    let item = derives[idx];
                    let customs = this.custom_derives_of_with(item as usize, Some(&mut memo));
                    let mut pm_list = Vec::with_capacity(customs.len());
                    let mut custom_idxs = Vec::with_capacity(customs.len());
                    for (k, c, path_tok) in customs {
                        custom_idxs.push(k);
                        if let Custom::Pm(m) = c {
                            pm_list.push((m, path_tok));
                        }
                    }
                    let inputs = if pm_list.is_empty() {
                        vec![]
                    } else {
                        let pieces = this.pm_configured(item as usize, true, NO_NODE);
                        let base_input = this.pm_tokens(&pieces);
                        let m_len = pm_list.len();
                        let mut v = Vec::with_capacity(m_len);
                        for _ in 1..m_len {
                            v.push(base_input.clone());
                        }
                        v.push(base_input);
                        v
                    };
                    let bgen = generate_with_custom(this, item, defer_bodies, &custom_idxs);
                    // SAFETY: block `b` exclusively owns `lo..hi` in `prepped`.
                    unsafe { slot_ptr.write(idx, (pm_list, inputs, bgen)) };
                }
            });
            for (slot, (&item, (pm_list, inputs, bgen))) in derives.iter().zip(prepped).enumerate() {
                builtin_gens.push(bgen);
                let u = self.pm_finish_derive(&mut p, item, pm_list, inputs, false, Some(slot));
                p.units.push(u);
            }
        } else if !derives.is_empty() {
            let mut memo = crate::driver::scope::ResolveCtxMemo::default();
            for (slot, &item) in derives.iter().enumerate() {
                let customs = self.custom_derives_of_with(item as usize, Some(&mut memo));
                let mut pm_list = Vec::with_capacity(customs.len());
                let mut custom_idxs = Vec::with_capacity(customs.len());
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
                    let base_input = self.pm_tokens(&pieces);
                    let m_len = pm_list.len();
                    let mut v = Vec::with_capacity(m_len);
                    for _ in 1..m_len {
                        v.push(base_input.clone());
                    }
                    v.push(base_input);
                    v
                };
                builtin_gens.push(generate_with_custom(self, item, defer_bodies, &custom_idxs));
                let u = self.pm_finish_derive(&mut p, item, pm_list, inputs, false, Some(slot));
                p.units.push(u);
            }
        }
        let lex_threads = self.pool.threads();
        let (raw_results, mut builtins) = if p.jobs.is_empty() {
            let b = (!builtin_gens.is_empty()).then(|| lex_batched_builtins(builtin_gens, lex_threads));
            (vec![], b)
        } else if !builtin_gens.is_empty() {
            // Overlap CPU builtin-derive lexing with proc-macro host execution over the bridge pipes.
            std::thread::scope(|sc| {
                let lex_h = sc.spawn(move || lex_batched_builtins(builtin_gens, lex_threads));
                let host = self.pm.as_ref().expect("proc macros set up").host.clone();
                self.pm.as_mut().unwrap().invocations += p.jobs.len();
                let mut h = host.lock().unwrap_or_else(|e| e.into_inner());
                let mut cx = super::services::Services { ex: self, node: NO_NODE };
                let res = h.expand_many(&p.jobs, &mut cx);
                let b = lex_h.join().expect("builtin derive lex thread panicked");
                (res, Some(b))
            })
        } else {
            let host = self.pm.as_ref().expect("proc macros set up").host.clone();
            self.pm.as_mut().unwrap().invocations += p.jobs.len();
            let mut h = host.lock().unwrap_or_else(|e| e.into_inner());
            let mut cx = super::services::Services { ex: self, node: NO_NODE };
            (h.expand_many(&p.jobs, &mut cx), None)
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
                for a in first_dyn..out.symbol_count().min(b.sym_map.len()) {
                    let s = &b.bytes[slo[a] as usize..shi[a] as usize];
                    if let Some(id) = self.syms.peek(&self.src, s) {
                        b.sym_map[a] = id;
                    }
                }
            }
        }
        let mut results: Vec<Option<Result<PmOut, String>>> = raw_results.into_iter().map(Some).collect();
        if results.len() != p.jobs.len() {
            results = (0..p.jobs.len()).map(|_| Some(Err("proc-macro host: outputs missing".into()))).collect();
        }
        let (pre_syms, pre_ranges) = self.pre_resolve_pm_syms(&results);
        let total_pm_toks: usize = if let Some(&(_, hi)) = pre_ranges.last() {
            hi
        } else {
            results
                .iter()
                .filter_map(|r| r.as_ref()?.as_ref().ok()?.tokens.as_ref().ok())
                .map(Vec::len)
                .sum()
        };
        let add_toks = builtin_toks + total_pm_toks + total_pm_toks / 8;
        let add_bytes = builtin_bytes + total_pm_toks.saturating_mul(6);
        if add_toks > 0 {
            self.toks.reserve(add_toks);
        }
        if add_bytes > 0 {
            self.src.ext.reserve(add_bytes);
        }
        let Prep { jobs, decls, units } = p;
        let mut done = Done { jobs, decls, results, builtins, pre_syms, pre_ranges };
        for u in units {
            self.pm_apply(u, &mut done, outs, st);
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
    fn pm_prep_attrs(&mut self, p: &mut Prep) {
        if self.attr_pending.is_empty() {
            return;
        }
        let mut items = std::mem::take(&mut self.attr_pending);
        items.sort_unstable();
        items.dedup();
        self.prescan_uses();
        let mut memo = crate::driver::scope::ResolveCtxMemo::default();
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
            let Some((attr, Custom::Pm(m), content)) = self.attr_macro_of_with(n, Some(&mut memo)) else {
                self.attr_pending.push(item);
                continue;
            };
            let before = self.derives_before(n, attr);
            let stmts = self.stmt_position(n);
            let derives = (!before.is_empty()).then(|| {
                let dead = self.dead[n..self.arena.end(n)].to_vec();
                let u = self.pm_prep_derive(p, item, true);
                for &d in &before {
                    let end = self.arena.end(d as usize);
                    self.dead[d as usize..end].fill(1);
                }
                (Box::new(u), dead)
            });
            let (step, mixed) = self.pm_prep_attr(p, item, attr, m, content);
            p.units.push(Unit::Attr { item, m, derives, step, mixed, stmts });
        }
    }

    /// `pm_attr`, prepared: the job and the expansion's mixed-site context.
    fn pm_prep_attr(&mut self, p: &mut Prep, item: u32, attr: u32, m: u32, (lo, hi): (usize, usize)) -> (Step, u32) {
        let n = item as usize;
        let Some(d) = self.pm_decl(m) else { return (Step::Failed("not a proc macro".into()), 0) };
        let (_, _, path_end) = self.pm_attr_path(lo, hi);
        let g = self.pm_begin(m, lo as u32, hi as u32);
        let attr_toks = if path_end < hi && crate::tok::kind::is_open(self.toks.kind[path_end]) {
            self.pm_tokens(&[input::Piece::Run(path_end + 1, hi - 1)])
        } else {
            Vec::new()
        };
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

    /// `pm_bang`, prepared.
    fn pm_prep_bang(&mut self, p: &mut Prep, node: u32, m: u32, call: &Call) -> Step {
        self.pm_prep_bang_with(p, node, m, call, None)
    }

    /// `custom_derives` of one item, prepared: its proc-macro derives' jobs, in list order.
    fn pm_prep_derive(&mut self, p: &mut Prep, item: u32, eager: bool) -> Unit {
        let pm_list: Vec<(u32, u32)> = self
            .custom_derives_of(item as usize)
            .into_iter()
            .filter_map(|(_, c, path_tok)| match c {
                Custom::Pm(m) => Some((m, path_tok)),
                Custom::Rules(_) => None,
            })
            .collect();
        let inputs = if pm_list.is_empty() {
            vec![]
        } else {
            let pieces = self.pm_configured(item as usize, true, NO_NODE);
            let base_input = self.pm_tokens(&pieces);
            let m_len = pm_list.len();
            let mut v = Vec::with_capacity(m_len);
            for _ in 1..m_len {
                v.push(base_input.clone());
            }
            v.push(base_input);
            v
        };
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

    /// Resolves already-known identifiers, lifetimes, and literal suffixes across all `PmOut` streams in parallel
    /// (read-only `syms.peek`) into one flat table so `pm_append_with_syms` skips serial hash probes on ~99% of tokens
    /// while preserving exact serial interning order for genuinely new symbols.
    fn pre_resolve_pm_syms(
        &mut self,
        results: &[Option<Result<PmOut, String>>],
    ) -> (Vec<u32>, Vec<(usize, usize)>) {
        let mut total = 0usize;
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(results.len());
        for r in results {
            let len = r
                .as_ref()
                .and_then(|o| o.as_ref().ok())
                .and_then(|p| p.tokens.as_ref().ok())
                .map_or(0, Vec::len);
            ranges.push((total, total + len));
            total += len;
        }
        if total < 4096 {
            return (Vec::new(), Vec::new());
        }
        let _span = concorde_cpu::trace::span("pm_turn: pre-resolve output symbols (parallel)");
        self.syms.prepare(&self.src);
        const CHUNK: usize = 2048;
        let mut chunks: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(total.div_ceil(CHUNK) + results.len());
        for (j, &(lo, hi)) in ranges.iter().enumerate() {
            let len = hi - lo;
            let mut off = 0usize;
            while off < len {
                let end = (off + CHUNK).min(len);
                chunks.push((j, off, end, lo + off));
                off = end;
            }
        }
        let mut buf: Vec<u32> = Vec::with_capacity(total);
        let dst = concorde_cpu::RawSlice::new(buf.as_mut_ptr(), total);
        let this: &Expander = &*self;
        this.par_each(chunks.len(), total / 64, |ci| {
            let (j, off, end, base) = chunks[ci];
            let toks = results[j]
                .as_ref()
                .and_then(|o| o.as_ref().ok())
                .and_then(|p| p.tokens.as_ref().ok())
                .expect("chunk belongs to Ok tokens");
            // SAFETY: chunks partition `0..total` into disjoint slices of `buf`'s reserved capacity.
            let out = unsafe { dst.slice_mut(base, base + (end - off)) };
            for (slot, t) in out.iter_mut().zip(&toks[off..end]) {
                *slot = match t.tag {
                    tag::IDENT if t.text != "$crate" => this.syms.peek(&this.src, t.text.as_bytes()).unwrap_or(NO_SYM),
                    tag::LIFETIME => this.syms.peek(&this.src, t.text.as_bytes()).unwrap_or(NO_SYM),
                    tag::LIT => t
                        .suffix
                        .as_deref()
                        .and_then(|s| this.syms.peek(&this.src, s.as_bytes()))
                        .unwrap_or(NO_SYM),
                    _ => NO_SYM,
                };
            }
        });
        // SAFETY: every index in `0..total` was written by exactly one chunk above.
        unsafe { buf.set_len(total) };
        (buf, ranges)
    }

    /// Appends one pre-lexed builtin derive from `BatchedBuiltins` in exact `derives_on_cpu` order.
    fn pm_apply_builtin(&mut self, item: u32, slot: usize, batched: &mut BatchedBuiltins) -> (Out, bool) {
        let at = self.toks.len() as u32;
        let Some(entry) = batched.entries[slot].take() else {
            return (Out::new(at, at, item, NO_NODE, 0, 0, (0, 0)), true);
        };
        match entry {
            Ok(None) => (Out::new(at, at, item, NO_NODE, 0, 0, (0, 0)), true),
            Err(msg) => {
                self.diags.push(Diag { node: item, msg });
                (Out::new(at, at, item, NO_NODE, 0, 0, (0, 0)), false)
            }
            Ok(Some((lex_idx, bodies))) => {
                let call_tok = self.arena.tok_lo[item as usize];
                let call_ctx = self.toks.ctx[call_tok as usize];
                let ctx =
                    self.hyg.begin(batched.bi_clone, crate::hygiene::TRANSP_SEMI, &[0], call_tok, call_ctx).1;
                let Some(j) = lex_idx else {
                    return (Out::new(at, at, item, NO_NODE, 0, ctx, (0, 0)), true);
                };
                let out = match &batched.lexed {
                    Ok(Some(out)) => out,
                    Ok(None) => return (Out::new(at, at, item, NO_NODE, 0, ctx, (0, 0)), true),
                    Err(msg) => {
                        self.diags.push(Diag { node: item, msg: msg.clone() });
                        return (Out::new(at, at, item, NO_NODE, 0, 0, (0, 0)), false);
                    }
                };
                let (b0, b1) = (batched.fs[j] as usize, batched.fs[j + 1] as usize);
                let (t0, t1) = (out.file_token_start[j] as usize, out.file_token_start[j + 1] as usize);
                let count = t1 - t0;
                let (okind, oflags, olo, ohi, oaux) = (out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
                let (osym_lo, osym_hi) = (out.sym_lo(), out.sym_hi());
                let mut derive_defers = Vec::with_capacity(bodies.len());
                let mut body_k = 0usize;
                let lo = {
                    let Expander { toks: out_toks, src, syms, .. } = self;
                    let (base, _) = src.add(&batched.bytes[b0..b1]);
                    let shift = base.wrapping_sub(batched.fs[j]);
                    let lo = out_toks.len();
                    out_toks.reserve(count);
                    // SAFETY: `count` elements were reserved past `lo` on all 6 columns; `out_toks` is not resized
                    // until `set_len`.
                    let (kp, fp, lp, hp, ap, cp) = unsafe {
                        (
                            out_toks.kind.as_mut_ptr().add(lo),
                            out_toks.flags.as_mut_ptr().add(lo),
                            out_toks.lo.as_mut_ptr().add(lo),
                            out_toks.hi.as_mut_ptr().add(lo),
                            out_toks.aux.as_mut_ptr().add(lo),
                            out_toks.ctx.as_mut_ptr().add(lo),
                        )
                    };
                    for off in 0..count {
                        let q = t0 + off;
                        let kd = okind[q];
                        let raw_a = oaux[q];
                        let aux = if kd == kind::IDENT || kd == kind::LIFETIME || (kind::is_lit(kd) && raw_a != NO_SYM) {
                            let mapped = if (raw_a as usize) < batched.sym_map.len() {
                                let cached = batched.sym_map[raw_a as usize];
                                if cached != NO_NODE {
                                    cached
                                } else {
                                    let s = &batched.bytes
                                        [osym_lo[raw_a as usize] as usize..osym_hi[raw_a as usize] as usize];
                                    let id = syms.intern(src, s);
                                    batched.sym_map[raw_a as usize] = id;
                                    id
                                }
                            } else {
                                raw_a
                            };
                            if kd == kind::IDENT && Some(raw_a) == batched.lex_crate_sym {
                                DOLLAR_CRATE
                            } else {
                                mapped
                            }
                        } else {
                            raw_a
                        };
                        if !bodies.is_empty() && kd == kind::IDENT && Some(raw_a) == batched.lex_body_sym && off > 0 {
                            derive_defers.push(((lo + off) as u32 - 1, bodies[body_k]));
                            body_k += 1;
                        }
                        // SAFETY: `off < count` and `count` elements were reserved past `lo` on all 6 columns.
                        unsafe {
                            *kp.add(off) = kd;
                            *fp.add(off) = oflags[q];
                            *lp.add(off) = olo[q].wrapping_add(shift);
                            *hp.add(off) = ohi[q].wrapping_add(shift);
                            *ap.add(off) = aux;
                            *cp.add(off) = ctx;
                        }
                    }
                    // SAFETY: all `count` tokens in `lo..lo + count` were initialized across all 6 columns.
                    unsafe { out_toks.set_len(lo + count) };
                    lo
                };
                debug_assert_eq!(body_k, bodies.len());
                let hi = lo + count;
                self.mark_derive_edition(item, lo, hi);
                let mut o = Out::new(lo as u32, hi as u32, item, NO_NODE, 0, ctx, (0, 0));
                o.derive_defers = derive_defers;
                (o, true)
            }
        }
    }

    /// One expansion of the turn, made: its output appended, its `Out` recorded.
    fn pm_apply(&mut self, u: Unit, done: &mut Done, outs: &mut Vec<Out>, st: &mut RoundStats) {
        match u {
            Unit::Derive { item, steps, eager, builtin } => {
                let (mut o, mut ok) = if let (Some(slot), Some(batched)) = (builtin, done.builtins.as_mut()) {
                    self.pm_apply_builtin(item, slot, batched)
                } else {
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
                    (o, failed == 0)
                };
                for s in steps {
                    match self.pm_output(s, done) {
                        Ok(_) => st.derives += 1,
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
            Unit::Attr { item, m, derives, step, mixed, stmts } => {
                let derived = derives.and_then(|(u, mut dead)| {
                    // The derives see the item as they would have before the turn marked it.
                    let n = item as usize;
                    let end = n + dead.len();
                    self.dead[n..end].swap_with_slice(&mut dead);
                    let before = outs.len();
                    self.pm_apply(*u, done, outs, st);
                    self.dead[n..end].swap_with_slice(&mut dead);
                    (outs.len() > before).then(|| outs.pop()).flatten()
                });
                match self.pm_output(step, done) {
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
            Unit::Bang { node, m, args, step } => match self.pm_output(step, done) {
                Ok((lo, hi)) => {
                    outs.push(Out::new(lo as u32, hi as u32, node, m, 0, 0, args));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.diags.push(Diag { node, msg });
                    st.failed += 1;
                }
            },
        }
    }

    /// A step's output appended (`pm_received`, `pm_append_with_syms`): its token range.
    fn pm_output(&mut self, s: Step, done: &mut Done) -> Result<(usize, usize), String> {
        let j = match s {
            Step::Job(j) => j,
            Step::Failed(msg) => return Err(msg),
        };
        let out = done.results[j].take().unwrap_or_else(|| Err("proc-macro host: an output taken twice".into()));
        let node = done.jobs[j].node;
        let toks = self.pm_received(node, &done.decls[j], out)?;
        let pre = done.pre_ranges.get(j).map(|&(lo, hi)| &done.pre_syms[lo..hi]);
        self.pm_append_with_syms(&toks, pre, self.crate_of(node))
    }
}

/// Lexes all non-empty builtin derive texts of a `pm_turn` in one single `CpuLexer::lex_blocking` call (independent
/// of `&Expander`, so it overlaps with `PmHost::expand_many`).
fn lex_batched_builtins(builtin_gens: Vec<Result<Option<Gen>, String>>, threads: usize) -> BatchedBuiltins {
    let _span = concorde_cpu::trace::span("pm_turn: lex batched builtin derives");
    let total: usize =
        builtin_gens.iter().filter_map(|r| r.as_ref().ok().and_then(|o| o.as_ref())).map(|g| g.text.len()).sum();
    let mut bytes = Vec::with_capacity(total);
    let mut fs = vec![0u32];
    let mut entries: Vec<Option<Result<Option<(Option<usize>, Vec<u32>)>, String>>> =
        Vec::with_capacity(builtin_gens.len());
    for gen_res in builtin_gens {
        match gen_res {
            Ok(Some(Gen { text, bodies })) => {
                if text.is_empty() {
                    entries.push(Some(Ok(Some((None, bodies)))));
                } else {
                    let lex_idx = fs.len() - 1;
                    bytes.extend_from_slice(text.as_bytes());
                    fs.push(bytes.len() as u32);
                    entries.push(Some(Ok(Some((Some(lex_idx), bodies)))));
                }
            }
            Ok(None) => entries.push(Some(Ok(None))),
            Err(e) => entries.push(Some(Err(e))),
        }
    }
    let (lexed, sym_map, lex_crate_sym, lex_body_sym) = if bytes.is_empty() {
        (Ok(None), vec![], None, None)
    } else {
        let lex_res = if bytes.len() < 16_384 || threads <= 1 {
            concorde_lex::cpu::CpuLexer::new(1).lex_blocking(&bytes, &fs)
        } else {
            static PM_BUILTIN_LEXER: std::sync::OnceLock<concorde_lex::cpu::CpuLexer> = std::sync::OnceLock::new();
            let lexer = PM_BUILTIN_LEXER.get_or_init(|| {
                let n = concorde_cpu::Capabilities::global().cpu_threads.div_ceil(4).clamp(2, 4);
                concorde_lex::cpu::CpuLexer::new(n)
            });
            lexer.lex_blocking(&bytes, &fs)
        };
        match lex_res {
            Ok(out) => {
                let n_syms = out.symbol_count();
                let first_dyn = FIRST_DYNAMIC as usize;
                let mut sym_map = vec![NO_NODE; n_syms];
                for (i, slot) in sym_map.iter_mut().enumerate().take(first_dyn.min(n_syms)) {
                    *slot = i as u32;
                }
                let (slo, shi) = (out.sym_lo(), out.sym_hi());
                let mut lex_crate_sym = None;
                let mut lex_body_sym = None;
                for a in first_dyn..n_syms {
                    let s = &bytes[slo[a] as usize..shi[a] as usize];
                    if s == b"__concorde_crate" {
                        lex_crate_sym = Some(a as u32);
                    } else if s == b"__concorde_body" {
                        lex_body_sym = Some(a as u32);
                    }
                }
                (Ok(Some(out)), sym_map, lex_crate_sym, lex_body_sym)
            }
            Err(e) => (Err(e), vec![], None, None),
        }
    };
    BatchedBuiltins { bytes, fs, lexed, sym_map, lex_crate_sym, lex_body_sym, bi_clone: NO_NODE, entries }
}

/// What the host made of the turn's jobs, taken as the expansions are made.
struct Done {
    jobs: Vec<PmJob>,
    decls: Vec<PmDecl>,
    results: Vec<Option<Result<PmOut, String>>>,
    builtins: Option<BatchedBuiltins>,
    pre_syms: Vec<u32>,
    pre_ranges: Vec<(usize, usize)>,
}
