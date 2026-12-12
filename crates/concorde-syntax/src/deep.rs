//! A fragment pass and its nested bodies in one command batch.
//!
//! `parse_frags` with `deep` used to run the units pass and then `parse_all_bodies`: per body pass, a body table built
//! from the relocated arena (a batch of its own), the pass (another batch) and a relocation of every record so far.
//! Here the body passes follow the units pass in the same batch. After the levels of a pass, the per-token node counts
//! and their scan are recomputed over the record pool, and `syn_deep_queue` queues every record that the relocated
//! arena would show as an unparsed body leaf (a body kind with subtree size 1, the entries of `build_body_table`) as a
//! unit of the next pass, which runs with the cut parameters of `parse_bodies`. The pool is relocated once, at the end.
//!
//! `DEEP_PASSES` body passes are encoded (the std graph needs 2); a pass with no unit costs its count, scan and empty
//! levels. A final count over the pool (`CTL_PROBE`) says whether bodies are still waiting, and then the remaining
//! passes run as before (`parse_all_bodies_from`), so the result is always that of the units pass followed by
//! `parse_all_bodies`: the same arena and errors as the CPU twin (`frags::cpu_parse_frags`).
//!
//! `queue_twin` is the kernel-shaped CPU twin of `syn_deep_queue`; on the arenas of the std bodies it selects exactly
//! the body table, and the longest rank walk it measured bounds the kernel's (`RANK_FUEL`).

use crate::isa::*;
use crate::parse::{ParseLimits, ParseResult, Parser};
use crate::pass::{Inputs, Pass, Pool};
use crate::shaderdefs::NONE;
use crate::tree::{TokenInput, TokenTrees, encode_token_trees};
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, PendingBatch, ops};

/// Body passes encoded into the batch of the units pass (`CONCORDE_DEEP_PASSES` overrides, for tests; 0 runs every
/// body pass as a batch of its own, the old way).
pub const DEEP_PASSES: usize = 3;

/// Steps of the rank walk of `syn_deep_queue`: the chain of ancestors that start at the same token as a record (a
/// method chain, say). The std bodies need at most `queue_twin`'s measured maximum, far below this.
pub const RANK_FUEL: u32 = 4096;

/// Body passes to encode with the units pass.
pub fn deep_passes() -> usize {
    std::env::var("CONCORDE_DEEP_PASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(DEEP_PASSES)
}

/// Kernel-shaped twin of `syn_deep_queue` over a record pool (`head`, `pref`, `tok`, `thi`, one entry per record, 0
/// heads unused) and the exclusive scan `s` of its per-token node counts: the unit each record queues, in record order,
/// and the longest rank walk. `None` if a walk would exceed `RANK_FUEL`.
pub fn queue_twin(head: &[u32], pref: &[u32], tok: &[u32], thi: &[u32], s: &[u32]) -> Option<(Vec<[u32; 4]>, u32)> {
    let (first, last) = (crate::ast::FN_BODY as u32, crate::ast::CONST_ARG as u32);
    let mut units = vec![];
    let mut longest = 0;
    for r in 0..head.len() {
        let kind = head[r] & 0xFFFF;
        if head[r] == 0 || kind < first || kind > last {
            continue;
        }
        let t = tok[r];
        let (mut j, mut q, mut fuel) = (0u32, pref[r], RANK_FUEL);
        while q != NONE && tok[q as usize] == t {
            if fuel == 0 {
                return None;
            }
            fuel -= 1;
            j += 1;
            q = pref[q as usize];
        }
        longest = longest.max(j);
        let hi = thi[r];
        if s[hi as usize] - (s[t as usize] + j) == 1 {
            units.push([t, hi, r as u32, ENTRY_BODY_BASE + (kind - first)]);
        }
    }
    Some((units, longest))
}

/// Where the passes of a deep batch sit in the level index space.
struct Layout {
    /// Levels of the units pass and of each body pass.
    l0: usize,
    lb: usize,
    passes: usize,
}

impl Layout {
    /// First level of body pass `p` (1-based); every pass ends with a planning-only level that closes it.
    fn base(&self, p: usize) -> usize {
        self.l0 + 1 + (p - 1) * (self.lb + 1)
    }

    /// The planning-only level that closes pass `p` (0 = the units pass): units queued in the pass's last level that
    /// never ran sit there (a leftover: more levels are needed).
    fn end(&self, p: usize) -> usize {
        if p == 0 { self.l0 } else { self.base(p) + self.lb }
    }

    fn total(&self) -> usize {
        self.end(self.passes)
    }
}

/// The buffers of a deep fragment pass, allocated ahead for an expected size and made resident by a batch that touches
/// each of them (the driver wires and maps fresh buffers when a command buffer first uses them: about 4 ms for the
/// 200 MB of the std bodies, otherwise paid by the parse's own batch). Used once, by `Parser::parse_frags_with`.
pub struct FragScratch {
    /// Tokens and units it was sized for, and the limits that sizing gives.
    n_tokens: usize,
    n_units: usize,
    lim: ParseLimits,
    levels: usize,
    pass: Pass,
    pool: Pool,
    resident: Option<PendingBatch>,
}

impl FragScratch {
    /// Whether a pass over `n` tokens in `n_units` units fits (then its limits are used instead of the exact ones).
    fn fits(&self, n: usize, n_units: usize, lb: usize) -> bool {
        n <= self.n_tokens
            && n_units <= self.n_units
            && self.levels == Layout { l0: self.lim.levels, lb, passes: deep_passes() }.total()
    }
}

impl Parser {
    /// Allocates the buffers of a deep fragment pass over about `n_tokens` tokens in `n_units` units and commits the
    /// batch that makes them resident (see `FragScratch`).
    pub fn frag_scratch(&self, ctx: &MetalContext, n_tokens: usize, n_units: usize) -> Result<FragScratch, String> {
        let lim = crate::frags::frag_limits(n_tokens, n_units);
        let levels =
            Layout { l0: lim.levels, lb: ParseLimits::for_bodies(0, 0, 0).levels, passes: deep_passes() }.total();
        let pass = self.alloc_pass_levels(ctx, n_tokens, &lim, levels)?;
        let pool = Pool::new(ctx, lim.pool_cap)?;
        let b = ctx.begin_batch()?;
        let a = &pass.ast;
        let words = [&pass.stack, &pass.counts, &pass.scan, &a.head, &a.parent, &a.size, &a.tok_lo, &a.tok_hi];
        let more = [&a.payload, &a.rec, &pool.head, &pool.pref, &pool.tok, &pool.thi, &pool.pay, &pool.at];
        for buf in words.into_iter().chain(more) {
            ops::encode_copy_u32(ctx, &b, buf, buf, 1usize)?;
        }
        for buf in [pass.uq.reinterpret::<u32>(), pass.uerr.reinterpret::<u32>(), pass.ustat.reinterpret::<u32>()] {
            ops::encode_copy_u32(ctx, &b, &buf, &buf, 1usize)?;
        }
        Ok(FragScratch { n_tokens, n_units, lim, levels, pass, pool, resident: Some(b.commit()) })
    }

    /// The units pass seeded with `seeds` plus every body pass (`parse_all_bodies`), with the first `deep_passes()`
    /// body passes in its batch. Returns the result and the number of body passes that had units.
    pub(crate) fn parse_deep(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        lim: ParseLimits,
        scratch: Option<FragScratch>,
    ) -> Result<(ParseResult, usize), String> {
        if deep_passes() == 0 {
            let (trees, seeds, _) = self.frag_trees(ctx, tokens, entries.as_slice())?;
            let res = self.parse_seeded(ctx, &trees, tokens, lim, Some(&seeds))?;
            return self.parse_all_bodies_from(ctx, &trees, tokens, res, 0);
        }
        let (trees, att, pending) = self.deep_begin(ctx, tokens, entries, lim, scratch)?;
        self.deep_end(ctx, tokens, entries, &trees, att, pending)
    }

    /// The first attempt of a deep batch, committed: the token trees go into its batch (a retry reuses them).
    pub(crate) fn deep_begin(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        lim: ParseLimits,
        scratch: Option<FragScratch>,
    ) -> Result<(TokenTrees, Attempt, PendingBatch), String> {
        let first = ctx.begin_batch()?;
        let trees = encode_token_trees(ctx, &first, tokens)?;
        let lb = ParseLimits::for_bodies(0, 0, 0).levels;
        let (att, pending) = self.deep_attempt(ctx, tokens, entries, &trees, first, lim, lb, scratch)?;
        Ok((trees, att, pending))
    }

    /// Waits for an attempt and retries with larger capacities until one fits (at most 10 retries).
    pub(crate) fn deep_end(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        trees: &TokenTrees,
        att: Attempt,
        pending: PendingBatch,
    ) -> Result<(ParseResult, usize), String> {
        let (mut att, mut pending, mut retries) = (att, pending, 0);
        loop {
            let gpu_ms = pending.wait()?;
            match self.deep_settle(ctx, tokens, trees, att, gpu_ms, &mut retries)? {
                Ok(r) => return Ok(r),
                Err((lim, lb)) => {
                    let b = ctx.begin_batch()?;
                    (att, pending) = self.deep_attempt(ctx, tokens, entries, trees, b, lim, lb, None)?;
                }
            }
        }
    }

    /// Encodes one attempt into `b` (the seeds, the units pass, `deep_passes()` body passes, the queue and the
    /// relocation) with limits `lim` and `lb` levels per body pass, and commits it. Takes the buffers allocated ahead
    /// if they fit (with their limits: larger capacities do not change the result).
    #[allow(clippy::too_many_arguments)]
    fn deep_attempt(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        trees: &TokenTrees,
        b: CommandBatch,
        lim: ParseLimits,
        lb: usize,
        scratch: Option<FragScratch>,
    ) -> Result<(Attempt, PendingBatch), String> {
        let passes = deep_passes();
        // Cut parameters of a body pass (they depend on the environment only).
        let body = ParseLimits::for_bodies(0, 0, 0);
        let n = tokens.n;
        let mut lim = lim;
        let mut ahead = scratch;
        if let Some(r) = ahead.as_mut().and_then(|s| s.resident.take()) {
            r.wait()?;
        }
        let (mut pass, pool, lay) = match ahead.filter(|s| s.fits(n, tokens.n_files, lb)) {
            Some(s) => {
                lim = s.lim.clone();
                (s.pass, s.pool, Layout { l0: lim.levels, lb, passes })
            }
            None => {
                let lay = Layout { l0: lim.levels, lb, passes };
                (self.alloc_pass_levels(ctx, n, &lim, lay.total())?, Pool::new(ctx, lim.pool_cap)?, lay)
            }
        };
        pass.path_budget = crate::isa::DEEP_PATH;
        let inp = Inputs { trees, tokens, lim: &lim };
        b.bind_pipeline(ctx.pipeline("syn_frag_seeds"));
        b.set_buffer(0, &trees.file_tok);
        b.set_buffer(1, &trees.file_err);
        b.set_buffer(2, entries);
        b.set_buffer(3, &pass.uq);
        b.set_buffer(4, &pass.ctl);
        b.set_buffer(5, &pass.lvl);
        b.set_bytes(6, &(tokens.n_files as u32));
        b.dispatch_threads(tokens.n_files.max(1), 64);
        let mut params = self.params(&inp, pool.cap);
        for level in 0..lay.l0 {
            params.level = level as u32;
            self.encode_level(ctx, &b, &pass, &pool, &inp, level, Some(&params));
        }
        self.encode_level(ctx, &b, &pass, &pool, &inp, lay.end(0), None);
        let mut bp = params;
        (bp.split_min, bp.split_big, bp.chunk) = (body.split_min, body.split_big, body.chunk);
        for p in 1..=passes {
            self.encode_counts(ctx, &b, &pass, &pool, None, 0, n)?;
            encode_queue(ctx, &b, &pass, &pool, lim.unit_cap, false);
            for level in lay.base(p)..lay.end(p) {
                bp.level = level as u32;
                self.encode_level(ctx, &b, &pass, &pool, &inp, level, Some(&bp));
            }
            self.encode_level(ctx, &b, &pass, &pool, &inp, lay.end(p), None);
        }
        self.encode_counts(ctx, &b, &pass, &pool, None, 0, n)?;
        encode_queue(ctx, &b, &pass, &pool, lim.unit_cap, true);
        self.encode_relocate(ctx, &b, &pass, &pool, &pass.ast, lim.nodes_cap);
        Ok((Attempt { pass, pool, lay, lim }, b.commit()))
    }

    /// The result of a finished attempt (`Ok(Ok(..))`), or the larger limits and body-pass levels to retry with
    /// (`Ok(Err(..))`).
    #[allow(clippy::type_complexity)]
    fn deep_settle(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        trees: &TokenTrees,
        att: Attempt,
        gpu_ms: f64,
        retries: &mut usize,
    ) -> Result<Result<(ParseResult, usize), (ParseLimits, usize)>, String> {
        let Attempt { mut pass, pool, lay, mut lim } = att;
        let (passes, mut lb) = (lay.passes, lay.lb);
        let ctl = pass.ctl.as_slice();
        let (qtail, chunks, rank_over, probe) = (ctl[0] as usize, ctl[1] as usize, ctl[2], ctl[3]);
        if rank_over != 0 {
            return Err(format!("parser: a chain of nodes at one token exceeds {RANK_FUEL} (nested bodies)"));
        }
        let lvl = pass.lvl.as_slice();
        let leftover = |p: usize| lvl[lay.end(p) + 1] > lvl[lay.end(p)];
        let mut grow = false;
        if chunks * CHUNK as usize > lim.pool_cap {
            lim.pool_cap = ((chunks * CHUNK as usize).next_multiple_of(4096) * 5 / 4).max(lim.pool_cap * 2);
            grow = true;
        }
        if qtail > lim.unit_cap {
            lim.unit_cap = (qtail + qtail / 4 + 64).max(lim.unit_cap * 2);
            grow = true;
        }
        if leftover(0) {
            lim.levels *= 2;
            grow = true;
        }
        if (1..=passes).any(leftover) {
            lb *= 2;
            grow = true;
        }
        let stack_overflow = pass.uerr.as_slice()[..qtail.min(pass.uerr.len())].iter().any(|e| e[1] == ERR_STACK);
        if stack_overflow && lim.stack_words < lim.max_stack_words {
            lim.stack_words *= 4;
            grow = true;
        }
        if grow && *retries < 10 {
            *retries += 1;
            return Ok(Err((lim, lb)));
        }
        if grow {
            return Err(format!("parser capacities still exceeded after {retries} retries: {lim:?}"));
        }
        // Body passes that had units: a pass without any leaves the state as it was, so the ones after it have
        // none either.
        let ran = (1..=passes).take_while(|&p| lvl[lay.base(p) + 1] > lvl[lay.base(p)]).count();
        let total = pass.total.as_slice()[0] as usize;
        if total > lim.nodes_cap {
            // Only the arena was too small: the pool and positions are intact, so just scatter again.
            lim.nodes_cap = total + total / 8;
            pass.ast = crate::parse::Ast::alloc(ctx, lim.nodes_cap)?;
            let b = ctx.begin_batch()?;
            self.encode_relocate(ctx, &b, &pass, &pool, &pass.ast, lim.nodes_cap);
            b.commit_and_wait()?;
            *retries += 1;
        }
        let mut res = self.finish(pass, pool, trees, qtail, chunks, gpu_ms, *retries, lim)?;
        // `parse_all_bodies` gathers the errors of every pass, and each pass reports the delimiter errors again.
        let tree_errs: Vec<_> = res.errors.iter().filter(|e| e.unit == usize::MAX).cloned().collect();
        for _ in 0..ran {
            res.errors.extend(tree_errs.iter().cloned());
        }
        res.errors.sort_by_key(|e| (e.file, e.token));
        if probe == 0 || ran < passes {
            return Ok(Ok((res, ran)));
        }
        Ok(Ok(self.parse_all_bodies_from(ctx, trees, tokens, res, ran)?))
    }
}

/// One attempt of a deep batch: its buffers, layout and limits.
pub(crate) struct Attempt {
    pass: Pass,
    pool: Pool,
    lay: Layout,
    lim: ParseLimits,
}

/// `syn_deep_queue` over every record of the pool (`count_only`: into `CTL_PROBE` instead of the queue), right after
/// `encode_counts`.
fn encode_queue(ctx: &MetalContext, b: &CommandBatch, pass: &Pass, pool: &Pool, unit_cap: usize, count_only: bool) {
    // The dispatch arguments (one thread per record) are those `encode_counts` just planned.
    let pcap = pool.cap as u32;
    b.bind_pipeline(ctx.pipeline("syn_deep_queue"));
    b.set_buffer(0, &pool.head);
    b.set_buffer(1, &pool.pref);
    b.set_buffer(2, &pool.tok);
    b.set_buffer(3, &pool.thi);
    b.set_buffer(4, &pass.scan);
    b.set_buffer(5, &pass.uq);
    b.set_buffer(6, &pass.ctl);
    b.set_bytes(7, &[pcap, unit_cap as u32, count_only as u32, RANK_FUEL]);
    b.dispatch_threadgroups_indirect(&pass.arena_args, 0, 256);
}
