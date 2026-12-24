//! The `macro_rules!` calls of a round and the calls their outputs end with (`chain.rs`), depth first. Wave by wave,
//! the outputs of a wave are searched for the calls they end with and those are expanded as the next wave: a dependent
//! chain of up to 35 waves a round, most of them a handful of calls, each a pool job or three. Here a worker takes a
//! call of the round, expands it into a scratch buffer of its own, finds the calls of its output and expands those at
//! once, depth first, while the other workers do the same with other calls: one pool job for the whole round.
//!
//! The result must be what the waves give, token for token: they allocate hygiene contexts in wave order and place
//! every wave's outputs after the one before. So a nested expansion is made with *provisional* contexts (`PROV`, the
//! worker's id and a running number) in the worker's scratch; afterwards the waves are replayed on this thread in their
//! order (contexts allocated, outputs given their places, records made: no matching, no tokens), and every output is
//! copied to its place with its provisional contexts replaced by the real ones. Nothing an expansion computes depends
//! on the contexts or the place it gets: the matcher and the transcriber read token kinds, symbols and text, the scan
//! for calls too, and a `$crate` path's crate is read from the provisional context's expansion.
//!
//! A call that needs the host (`${concat(..)}`, which interns symbols in order) is expanded where the waves expand it:
//! one of the first wave in the replay, after the wave's other outputs are in place (the calls in its output then go
//! depth first on this thread); a nested one makes the round go wave by wave, from the start if no worker's result
//! was used yet, else from the wave where it is.

use super::chain::{TokCall, item_calls_in};
use super::jobs::{RuleJob, SyncSlotPtr, error_message};
use super::outs::{MAX_CHAIN, Out};
use super::*;
use crate::builtins::Call;
use crate::expand::{ExpandCaps, ExpandError, ExpandScratch, plan_rules_in_with};
use crate::isa::PS_NEEDS_HOST;
use crate::plan::{Cols, DeferRec, SrcCols, write_plan_raw_in};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Provisional contexts: this bit, the lane in the bits from `W_SHIFT`, a running number below.
const PROV: u32 = 1 << 31;
const W_SHIFT: u32 = 24;
const LOCAL: u32 = (1 << W_SHIFT) - 1;

/// Where a call's text is: a call of the first wave, or one in the output of a call of the first wave that needed the
/// host (`Out(x)`: `outs[x]`), is in the expander's buffer; a nested call in the output of another call of the same
/// lane (its scratch).
#[derive(Clone, Copy)]
enum Parent {
    Root,
    Out(u32),
    Spec(u32),
}

/// Lightweight outcome of a `Spec` expansion after its tokens are written directly into `Lane::toks`
/// (avoids retaining `PlanOut::ops` per invocation).
enum SpecPlan {
    Done {
        arm: u32,
        n_tok: u32,
        defers: Vec<DeferRec>,
        stack: Vec<u32>,
    },
    Host,
    Fail(String),
}

/// One call: of the first wave (`Parent::Root`), or nested.
struct Spec {
    parent: Parent,
    /// The node of the first wave's output the call descends from (the waves' `RuleJob::scope`).
    scope: u32,
    m: u32,
    /// First token of the path and the arguments, where the parent's text is.
    path_tok: u32,
    args: (u32, u32),
    /// `None`: a call past the last wave (its contexts are allocated, it is not expanded: as the waves do).
    planned: Option<SpecPlan>,
    /// The output in the lane's scratch (`SpecPlan::Done`).
    lo: u32,
    hi: u32,
    /// First provisional context (the running number).
    prov: u32,
    kids: Vec<u32>,
}

/// One worker's calls, their outputs, its reusable matcher/plan scratch, and its provisional contexts (running number
/// -> call). Kept from round to round (`Expander::lanes`): the scratch's pages and capacities are warmed once.
#[derive(Default)]
pub(crate) struct Lane {
    toks: Toks,
    specs: Vec<Spec>,
    prov_spec: Vec<u32>,
    scr: ExpandScratch,
    /// Reusable per-round replay tables (capacities stay warm across rounds).
    place: Vec<u32>,
    real: Vec<u32>,
    bases: Vec<u32>,
    /// A nested call needs the host.
    host: bool,
}

impl Lane {
    fn clear(&mut self) {
        self.toks.clear();
        self.specs.clear();
        self.prov_spec.clear();
        self.host = false;
    }
}

/// Fewer calls than this are expanded on the calling thread (as `jobs.rs`'s `PAR_MIN`: under load a pool job waits for
/// workers the scheduler took off their cores, and a round's few calls rarely hold more work than a wake costs).
const DFS_PAR_MIN: usize = 64;

/// What `rules_depth_first` did.
pub(super) enum Dfs {
    /// All of it.
    Done,
    /// Nothing: the waves do it all.
    Waves,
    /// The first wave and the waves before `outs[x..]`: the waves go on from the calls in those outputs.
    WavesFrom(usize),
}

/// A context: its real value (`lanes[w].real`: per lane, per provisional running number).
#[inline]
fn map(lanes: &[Lane], c: u32) -> u32 {
    if c & PROV != 0 { lanes[(c >> W_SHIFT & 0x7F) as usize].real[(c & LOCAL) as usize] } else { c }
}

impl Expander {
    /// The crate of a `$crate` token with context `c` (in the expander's buffer, or a lane's scratch whose provisional
    /// contexts `lane` has).
    fn dollar_crate(&self, c: u32, lane: &Lane) -> Option<u16> {
        let m = if c & PROV != 0 {
            let s = *lane.prov_spec.get((c & LOCAL) as usize)?;
            lane.specs[s as usize].m
        } else {
            self.hyg.dollar_crate_macro(c)?
        };
        Some(self.macros[m as usize].crate_id)
    }

    /// The round's `macro_rules!` calls `jobs` (their contexts taken) and the calls their outputs end with, and so on:
    /// expanded depth first on the pool, then replayed in wave order (module comment), the records pushed to `outs`.
    pub(super) fn rules_depth_first(&mut self, jobs: &[RuleJob], outs: &mut Vec<Out>, st: &mut RoundStats) -> Dfs {
        let span = concorde_cpu::trace::span_with(|| format!("rules: {} calls, depth first", jobs.len()));
        self.prescan_uses();
        let n = jobs.len();
        let threads = self.pool.threads().clamp(1, 126);
        let mut lanes = std::mem::take(&mut self.lanes);
        lanes.resize_with(threads + 1, Lane::default);
        lanes.truncate(threads + 1);
        for l in &mut lanes {
            l.clear();
        }
        // Per call: the worker that took it and its index in that worker's lane.
        let mut roots: Vec<(usize, u32)> = vec![(0, 0); n];
        let lane_ptr = SyncSlotPtr::new(lanes.as_mut_ptr());
        let root_ptr = SyncSlotPtr::new(roots.as_mut_ptr());
        // Big arguments first: the longest jobs then do not start last.
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by_key(|&j| std::cmp::Reverse(jobs[j as usize].call.args.1 - jobs[j as usize].call.args.0));
        let next = AtomicUsize::new(0);
        let defer = self.opts.defer_bodies;
        self.with_renames_read(|ren| {
            let this = &*self;
            let work = |id: usize| {
                if id >= threads {
                    return;
                }
                // SAFETY: `Pool::run_claimed` assigns each active worker a distinct `id` in `0..threads` (`lanes` has
                // `threads + 1` slots, and no other reference to `lanes` exists during `run_claimed`).
                let lane = unsafe { lane_ptr.get_mut(id) };
                if lane.toks.kind.capacity() < 8192 {
                    lane.toks.reserve(8192);
                }
                let mut memo = super::scope::ResolveCtxMemo::with_renames(ren);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= n {
                        break;
                    }
                    let j = order[k] as usize;
                    let job = &jobs[j];
                    let w = (&mut *lane, id, job.scope, defer, &mut memo);
                    let s = this.expand_spec(w, Parent::Root, job.m, job.call, job.ctx_base, 0);
                    // SAFETY: `order` is a permutation of `0..n` and each `k` is claimed once, so `roots[j]` is unique.
                    unsafe { root_ptr.write(j, (id, s)) };
                }
            };
            let total_args: usize = jobs.iter().map(|j| j.call.args.1 - j.call.args.0).sum();
            if (n >= DFS_PAR_MIN || (n >= 2 && total_args >= 1024)) && threads > 1 {
                this.pool.run_claimed(&work);
            } else {
                work(0);
            }
        });
        drop(span);
        let r = if lanes.iter().any(|l| l.host) {
            Dfs::Waves
        } else {
            let _span = concorde_cpu::trace::span("rules: replay");
            self.replay(jobs, &mut lanes, &roots, outs, st)
        };
        self.lanes = lanes;
        r
    }

    /// Takes call `c`, found in the text of `parent` (`depth`: its wave): resolves it and expands it (`expand_spec`)
    /// with provisional contexts. Returns its index in the lane, `None` if it is not one (a later round takes it, as
    /// the waves leave it).
    fn nested(&self, w: Worker<'_, '_>, parent: Parent, c: &TokCall, depth: usize) -> Option<u32> {
        let (lane, id, scope, defer, memo) = w;
        let src: &Toks = match parent {
            Parent::Spec(_) => &lane.toks,
            _ => &self.toks,
        };
        // As the waves: doc comments in the arguments leave the call to a later round.
        if src.kind[c.args.0..c.args.1].contains(&kind::DOC) {
            return None;
        }
        let dollar = match c.segs[0].0 {
            DOLLAR_CRATE => Some(self.dollar_crate(src.ctx[c.segs[0].1 as usize], lane)?),
            _ => None,
        };
        let m = self.resolve_path_with_memo(scope, &c.segs, dollar, memo)?;
        // Builtins and proc-macro stubs (`pm_is`) cannot be expanded as `macro_rules!` in a DFS chain: leave them in
        // the parsed output so the round's builtin / proc-macro turn runs them.
        if self.macros[m as usize].builtin != 0 || self.pm_is(m) {
            return None;
        }
        let prov = lane.prov_spec.len() as u32;
        lane.prov_spec.extend(std::iter::repeat_n(lane.specs.len() as u32, self.prog.macro_classes(m).len()));
        let call = Call { node: NONE, args: c.args, path_tok: c.path_tok };
        let base = PROV | (id as u32) << W_SHIFT | prov;
        Some(self.expand_spec((lane, id, scope, defer, memo), parent, m, call, base, depth))
    }

    /// Expands call `c` of macro `m` (`depth`: its wave; its text where `parent` says) with contexts from `ctx_base`
    /// into the lane's scratch, then the calls of its output. Returns its index in the lane.
    fn expand_spec(&self, w: Worker<'_, '_>, parent: Parent, m: u32, c: Call, ctx_base: u32, depth: usize) -> u32 {
        let (lane, id, scope, defer, memo) = w;
        let idx = lane.specs.len() as u32;
        let prov = ctx_base & LOCAL;
        let args = (c.args.0 as u32, c.args.1 as u32);
        let spec =
            Spec { parent, scope, m, path_tok: c.path_tok, args, planned: None, lo: 0, hi: 0, prov, kids: vec![] };
        lane.specs.push(spec);
        if depth >= MAX_CHAIN {
            return idx;
        }
        let src: &Toks = match parent {
            Parent::Spec(_) => &lane.toks,
            _ => &self.toks,
        };
        let caps = ExpandCaps::default();
        let transparent = self.prog.macros[m as usize][2] & crate::program::MF_TRANSPARENT != 0;
        let r = plan_rules_in_with(
            &self.prog,
            m,
            src,
            &self.toks,
            &self.src,
            c.args,
            ctx_base,
            &mut lane.scr,
            caps,
            None,
            defer && !transparent,
        );
        let arm = match r {
            Ok(arm) => arm,
            Err(ExpandError::Plan(PS_NEEDS_HOST)) => {
                // The first wave's are expanded in the replay (module comment).
                lane.host |= depth > 0;
                lane.specs[idx as usize].planned = Some(SpecPlan::Host);
                return idx;
            }
            Err(e) => {
                lane.specs[idx as usize].planned = Some(SpecPlan::Fail(error_message(e)));
                return idx;
            }
        };
        if transparent {
            let call_ctx = src.ctx[c.path_tok as usize];
            lane.scr.plan.make_transparent(call_ctx);
        }
        let lo = lane.toks.len();
        let n = lane.scr.plan.n_tok as usize;
        let (lane_src, cols) = Cols::spare_with_src(&mut lane.toks, n);
        let def_src = SrcCols::of(&self.toks);
        let args_src = match parent {
            Parent::Spec(_) => lane_src,
            _ => def_src,
        };
        // SAFETY: `cols` is the scratch's spare capacity past its length, written by this plan alone; `def_src` reads
        // the expander's immutable buffer and `lane_src` reads `lane.toks` below `lo` from the same raw-pointer
        // provenance as `cols`.
        unsafe { write_plan_raw_in(&lane.scr.plan.ops, def_src, args_src, &cols, 0) };
        // SAFETY: the plan wrote all `n` tokens.
        unsafe { lane.toks.set_len(lo + n) };
        let defers = std::mem::take(&mut lane.scr.plan.defers);
        let stack = std::mem::take(&mut lane.scr.plan.stack);
        let s = &mut lane.specs[idx as usize];
        (s.lo, s.hi) = (lo as u32, (lo + n) as u32);
        s.planned = Some(SpecPlan::Done { arm, n_tok: n as u32, defers, stack });
        let calls = item_calls_in(&lane.toks, lo, lo + n);
        let mut kids = Vec::with_capacity(calls.len());
        for k in calls {
            if let Some(s) = self.nested((&mut *lane, id, scope, defer, &mut *memo), Parent::Spec(idx), &k, depth + 1)
            {
                kids.push(s);
            }
        }
        lane.specs[idx as usize].kids = kids;
        idx
    }

    /// The waves, from the lanes: contexts allocated (the first wave has its own) and outputs placed in wave order,
    /// records pushed to `outs` as the waves push them, then every output copied to its place.
    fn replay(
        &mut self,
        jobs: &[RuleJob],
        lanes: &mut [Lane],
        roots: &[(usize, u32)],
        outs: &mut Vec<Out>,
        st: &mut RoundStats,
    ) -> Dfs {
        let host_roots = roots.iter().any(|&(w, i)| matches!(lanes[w].specs[i as usize].planned, Some(SpecPlan::Host)));
        // Per lane and call: its output's place (reusing warm allocations inside each `Lane`).
        for l in lanes.iter_mut() {
            l.place.clear();
            l.place.resize(l.specs.len(), NONE);
        }
        let base = self.toks.len();
        let mut end = base;
        // The outputs to copy to their places, in order: (lane, call).
        let mut copies: Vec<(usize, u32)> = Vec::with_capacity(roots.len());
        for &(w, i) in roots {
            if let Some(SpecPlan::Done { n_tok, .. }) = &lanes[w].specs[i as usize].planned {
                lanes[w].place[i as usize] = end as u32;
                end += *n_tok as usize;
                copies.push((w, i));
            }
        }
        if host_roots {
            // A call that needs the host is expanded after the wave's other outputs: they go to their places first.
            self.copy_outputs(lanes, false, &copies, base, end);
            copies.clear();
        }
        // The first wave's records, in job order; the calls of the outputs of the ones that needed the host, depth
        // first in the dedicated extra lane (the last slot of `lanes`).
        let first = outs.len();
        let extra = lanes.len() - 1;
        let mut wave = vec![];
        for (j, &(w, i)) in roots.iter().enumerate() {
            let job = &jobs[j];
            let args = (job.call.args.0 as u32, job.call.args.1 as u32);
            let lo = lanes[w].place[i as usize];
            let s = &mut lanes[w].specs[i as usize];
            match s.planned.take().expect("a call of the first wave is planned") {
                SpecPlan::Done { arm, n_tok, defers, stack } => {
                    let mut o = Out::new(lo, lo + n_tok, job.node, job.m, arm, job.ctx_base, args);
                    (o.defers, o.stack) = (defers, stack);
                    (o.scope, o.chain_of, o.path_tok) = (job.scope, job.chain_of, job.call.path_tok);
                    outs.push(o);
                    st.invocations += 1;
                    wave.extend(s.kids.iter().map(|&k| (w, k)));
                }
                SpecPlan::Fail(msg) => {
                    self.diags.push(Diag { node: job.scope, msg });
                    st.failed += 1;
                }
                SpecPlan::Host => {
                    let start = self.toks.len();
                    match self.expand_call(job.m, &job.call, Some(job.ctx_base), true) {
                        Ok(arm) => {
                            let mut o = self.out_of(start, job.node, job.m, arm);
                            (o.scope, o.chain_of, o.path_tok) = (job.scope, job.chain_of, job.call.path_tok);
                            let (x, lo, hi) = (outs.len() as u32, o.lo as usize, o.hi as usize);
                            outs.push(o);
                            st.invocations += 1;
                            st.fallbacks += 1;
                            let lane = &mut lanes[extra];
                            let mut memo = super::scope::ResolveCtxMemo::default();
                            for c in item_calls_in(&self.toks, lo, hi) {
                                let wk = (&mut *lane, extra, job.scope, self.opts.defer_bodies, &mut memo);
                                if let Some(k) = self.nested(wk, Parent::Out(x), &c, 1) {
                                    wave.push((extra, k));
                                }
                            }
                        }
                        Err(msg) => {
                            self.truncate_toks(start);
                            self.diags.push(Diag { node: job.scope, msg });
                            st.failed += 1;
                        }
                    }
                }
            }
        }
        if lanes[extra].host {
            // A nested call needs the host: the first wave is in place, the waves go on from its outputs.
            return Dfs::WavesFrom(first);
        }
        let base = self.toks.len();
        let mut end = if host_roots { base } else { end };
        let has_real = !wave.is_empty();
        if has_real {
            lanes[extra].place.clear();
            lanes[extra].place.resize(lanes[extra].specs.len(), NONE);
            for l in lanes.iter_mut() {
                l.real.clear();
                l.real.resize(l.prov_spec.len(), 0);
                // Per lane and call: the context base `Hygiene::begin` gave it (a macro without context classes takes
                // none, so its base is not among `real`).
                l.bases.clear();
                l.bases.resize(l.specs.len(), 0);
            }
            for depth in 1..=MAX_CHAIN {
                if wave.is_empty() {
                    break;
                }
                // Contexts, in wave order.
                for &(w, i) in &wave {
                    let (path, call_ctx, m, prov) = {
                        let s = &lanes[w].specs[i as usize];
                        let (path, call_ctx) = match s.parent {
                            Parent::Spec(p) => (
                                lanes[w].place[p as usize] + (s.path_tok - lanes[w].specs[p as usize].lo),
                                map(lanes, lanes[w].toks.ctx[s.path_tok as usize]),
                            ),
                            _ => (s.path_tok, self.toks.ctx[s.path_tok as usize]),
                        };
                        (path, call_ctx, s.m, s.prov)
                    };
                    let opaque = self.prog.macros[m as usize][2] & crate::program::MF_OPAQUE != 0;
                    let transp = if opaque { crate::hygiene::TRANSP_OPAQUE } else { crate::hygiene::TRANSP_SEMI };
                    let classes = self.prog.macro_classes(m);
                    let b = self.hyg.begin(m, transp, classes, path, call_ctx).1;
                    lanes[w].bases[i as usize] = b;
                    for c in 0..classes.len() as u32 {
                        lanes[w].real[(prov + c) as usize] = b + c;
                    }
                }
                if depth == MAX_CHAIN {
                    // The calls past the last wave: contexts only.
                    break;
                }
                let mut next = vec![];
                for &(w, i) in &wave {
                    let lane = &mut lanes[w];
                    // Where the parent's text starts (in the buffer, as it will be) and its first token where it is
                    // now: a place in its text is the same offset from the start.
                    let (chain_of, from) = match lane.specs[i as usize].parent {
                        Parent::Spec(p) => (lane.place[p as usize], lane.specs[p as usize].lo),
                        Parent::Out(x) => (outs[x as usize].lo, outs[x as usize].lo),
                        Parent::Root => unreachable!("a nested call has a parent"),
                    };
                    let reloc = |t: u32| chain_of + (t - from);
                    let b = lane.bases[i as usize];
                    let s = &mut lane.specs[i as usize];
                    match s.planned.take().expect("planned below the last wave") {
                        SpecPlan::Done { arm, n_tok, defers, stack } => {
                            let lo = end as u32;
                            end += n_tok as usize;
                            let mut o = Out::new(lo, end as u32, NONE, s.m, arm, b, (reloc(s.args.0), reloc(s.args.1)));
                            (o.defers, o.stack) = (defers, stack);
                            (o.scope, o.chain_of, o.path_tok) = (s.scope, chain_of, reloc(s.path_tok));
                            outs.push(o);
                            st.invocations += 1;
                            copies.push((w, i));
                            next.extend(s.kids.iter().map(|&k| (w, k)));
                            lane.place[i as usize] = lo;
                        }
                        SpecPlan::Fail(msg) => {
                            self.diags.push(Diag { node: s.scope, msg });
                            st.failed += 1;
                        }
                        SpecPlan::Host => {
                            unreachable!("a lane with a nested call that needs the host goes wave by wave")
                        }
                    }
                }
                wave = next;
            }
        }
        self.copy_outputs(lanes, has_real, &copies, base, end);
        Dfs::Done
    }

    /// Copies the outputs `copies` (lane, call) from the lanes' scratch to their places `base..end` (the end of the
    /// buffer), their provisional contexts made real (`lanes[w].real`).
    fn copy_outputs(&mut self, lanes: &[Lane], has_real: bool, copies: &[(usize, u32)], base: usize, end: usize) {
        if end == base {
            return;
        }
        debug_assert_eq!(self.toks.len(), base);
        let pool = self.pool;
        let cols = Cols::spare(&mut self.toks, end - base);
        let total_toks = end - base;
        let copy_block = if total_toks >= 16_384 && copies.len() < 128 { (copies.len() / 16).max(1) } else { 16 };
        let n_blocks = copies.len().div_ceil(copy_block);
        let weight = copies.len().max(total_toks / 256);
        // Schedule heaviest blocks first on multi-block parallel copies so giant macro outputs never tail-straggle.
        let order: Option<Vec<usize>> = if n_blocks >= 4 && weight >= 64 {
            let mut blk_weights: Vec<(usize, u32)> = (0..n_blocks)
                .map(|blk| {
                    let lo_j = blk * copy_block;
                    let hi_j = (lo_j + copy_block).min(copies.len());
                    let sum: u32 = copies[lo_j..hi_j]
                        .iter()
                        .map(|&(w, i)| {
                            let s = &lanes[w].specs[i as usize];
                            s.hi - s.lo
                        })
                        .sum();
                    (blk, sum)
                })
                .collect();
            blk_weights.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            Some(blk_weights.into_iter().map(|(blk, _)| blk).collect())
        } else {
            None
        };
        Self::par_each_on(pool, n_blocks, weight, |slot| {
            let blk = order.as_ref().map_or(slot, |o| o[slot]);
            let lo_j = blk * copy_block;
            let hi_j = (lo_j + copy_block).min(copies.len());
            for &(w, i) in &copies[lo_j..hi_j] {
                let s = &lanes[w].specs[i as usize];
                let (from, to, n) =
                    (s.lo as usize, lanes[w].place[i as usize] as usize - base, (s.hi - s.lo) as usize);
                let t = &lanes[w].toks;
                // SAFETY: output owns its place `to..to + n` in the spare range (places come from a running sum).
                unsafe {
                    cols.kind.slice_mut(to, to + n).copy_from_slice(&t.kind[from..from + n]);
                    cols.flags.slice_mut(to, to + n).copy_from_slice(&t.flags[from..from + n]);
                    cols.lo.slice_mut(to, to + n).copy_from_slice(&t.lo[from..from + n]);
                    cols.hi.slice_mut(to, to + n).copy_from_slice(&t.hi[from..from + n]);
                    cols.aux.slice_mut(to, to + n).copy_from_slice(&t.aux[from..from + n]);
                    let ctx = cols.ctx.slice_mut(to, to + n);
                    // Wave-0 (`Parent::Root`) outputs were expanded directly with their real `ctx_base` and real
                    // arguments, so they never carry provisional `PROV` contexts.
                    if !has_real || lanes[w].prov_spec.is_empty() || matches!(s.parent, Parent::Root) {
                        ctx.copy_from_slice(&t.ctx[from..from + n]);
                    } else {
                        let lane_real = &lanes[w].real;
                        for (d, &c) in ctx.iter_mut().zip(&t.ctx[from..from + n]) {
                            *d = if c & PROV != 0 {
                                debug_assert_eq!((c >> W_SHIFT & 0x7F) as usize, w);
                                lane_real[(c & LOCAL) as usize]
                            } else {
                                c
                            };
                        }
                    }
                }
            }
        });
        // SAFETY: every token of `base..end` was copied by exactly one output.
        unsafe { self.toks.set_len(end) };
    }
}

/// What a lane's work needs: the lane (with its reusable scratch), the lane's id, the scope (the node of the first
/// wave's output the calls descend from), whether bodies are deferred, and its per-worker resolution memo.
type Worker<'a, 'r> = (&'a mut Lane, usize, u32, bool, &'a mut super::scope::ResolveCtxMemo<'r>);
