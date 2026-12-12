//! A fragment pass and its nested bodies in a few command batches.
//!
//! `parse_frags` with `deep` used to run the units pass and then `parse_all_bodies`: per body pass, a body table built
//! from the relocated arena (a batch of its own), the pass (another batch) and a relocation of every record so far.
//! Here the body passes follow the units pass without the host in between. After the levels of a pass, the per-token
//! node counts and their scan are recomputed over the record pool, and `syn_deep_queue` queues every record that the
//! relocated arena would show as an unparsed body leaf (a body kind with subtree size 1, the entries of
//! `build_body_table`) as a unit of the next pass, which runs with the cut parameters of `parse_bodies`. The pool is
//! relocated once, at the end.
//!
//! `DEEP_PASSES` body passes are encoded (the std graph needs 2); a pass with no unit costs its count, scan and empty
//! levels. A final count over the pool (`CTL_PROBE`) says whether bodies are still waiting, and then the remaining
//! passes run as before (`parse_all_bodies_from`), so the result is always that of the units pass followed by
//! `parse_all_bodies`: the same arena and errors as the CPU twin (`frags::cpu_parse_frags`).
//!
//! Time (docs/GPU-SAFETY.md): the token trees are a command buffer of their own (`trees_ms`), the units pass another
//! (with a pool of `isa::DEEP_UNITS_POOL`), and the body passes, the final count and the relocation as few more as fit
//! (`Layout::buffers`; on the std graph one), each with a path budget of `isa::DEEP_PATH` and a pool of
//! `isa::DEEP_POOL`. The first gets its fuel from the host and every later one on the GPU (`syn_fuel_arm`, keeping a
//! drained pool drained). Every buffer's worst case (`buffer_ms`) is checked before its
//! commit. A batch of more than `MAX_DEEP_TOKENS` tokens, or one that runs out of fuel or needs more body passes than
//! the batch holds, is parsed by the CPU twin instead (`deep_end`): the same arena and errors.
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

/// The most tokens a deep batch takes on the GPU: its token trees stay within `safety::TARGET_MS` (`trees_ms`), and so do
/// the per-record kernels of its buffers. A larger batch is parsed by the CPU twin (`CONCORDE_DEEP_MAX_TOKENS` sets
/// another limit, for tests).
pub const MAX_DEEP_TOKENS: usize = 1_200_000;

fn max_deep_tokens() -> usize {
    std::env::var("CONCORDE_DEEP_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_DEEP_TOKENS)
}

/// Worst-case steps per token of the token trees (`tree::encode_token_trees`), each a load: classification, the depth
/// delta and its scan, the min tree, the checks, and `syn_tree_match`'s search for an open delimiter's close (at most 31
/// at the leaf level, then 31 up and 32 down per level of the min tree: about 283 for the 5 levels of a million tokens;
/// at most every second token is an open one that finds its close, every token one that does not, about 155 each).
pub const TREE_STEPS_PER_TOKEN: f64 = 150.0;

/// The worst case of the token trees of `n` tokens, a command buffer of their own (load class: streaming kernels).
pub fn trees_ms(n: usize) -> f64 {
    n as f64 * TREE_STEPS_PER_TOKEN / concorde_gpu::safety::STEPS_PER_US / 1e3
}

/// The worst case of one command buffer of a deep batch over `n` tokens and a record pool of `recs` records that holds
/// the passes `passes` (0: the units pass) and maybe the final count and the relocation (`last`), with a pool of `pool`:
/// the levels' path budget and the pool in the conservative class (`syn_parse`), plus in the load class the walks of
/// `syn_deep_queue` (a pass after the first queues: `RANK_FUEL` links in a row) and `syn_rec_pos` (`REC_WALK_MAX`),
/// and the per-element kernels: per body pass and the final count the node counts and their scan (4 words a token) and
/// the queue (2 a record), the relocation 9 a record, the seeds and the planning kernels 2 a unit.
pub fn buffer_ms(n: usize, recs: usize, units: usize, passes: std::ops::Range<usize>, last: bool, pool: u32) -> f64 {
    use concorde_gpu::safety::{STEP_NS, STEPS_PER_US, branchy_buffer_ms};
    let counts = passes.len() - (passes.start == 0) as usize + last as usize;
    let mut latency_ms = (RANK_FUEL as f64 * counts as f64) * STEP_NS / 1e6;
    let mut elems = counts as f64 * (4.0 * n as f64 + 2.0 * recs as f64) + 2.0 * units as f64;
    if last {
        latency_ms += REC_WALK_MAX as f64 * STEP_NS / 1e6;
        elems += 9.0 * recs as f64;
    }
    branchy_buffer_ms(&[DEEP_PATH as u64], 0, pool as u64) + latency_ms + elems / STEPS_PER_US / 1e3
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

    /// The passes (0: the units pass) of each command buffer and its pool: the units pass alone (`DEEP_UNITS_POOL`),
    /// then the body passes as many to a buffer as fit `safety::TARGET_MS` (`buffer_ms` over `n` tokens, `recs`
    /// records, `units` units); the last buffer also holds the final count and the relocation. `None` if one pass
    /// alone does not fit.
    fn buffers(&self, n: usize, recs: usize, units: usize) -> Option<Vec<(std::ops::Range<usize>, u32)>> {
        let fits = |r: std::ops::Range<usize>, pool| {
            let last = r.end == self.passes + 1;
            buffer_ms(n, recs, units, r, last, pool) <= concorde_gpu::safety::TARGET_MS
        };
        if !fits(0..1, DEEP_UNITS_POOL) {
            return None;
        }
        let mut out = vec![(0..1, DEEP_UNITS_POOL)];
        let mut lo = 1;
        while lo <= self.passes {
            let mut hi = lo + 1;
            while hi <= self.passes && fits(lo..hi + 1, DEEP_POOL) {
                hi += 1;
            }
            if !fits(lo..hi, DEEP_POOL) {
                return None;
            }
            out.push((lo..hi, DEEP_POOL));
            lo = hi;
        }
        Some(out)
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

    /// The first attempt of a deep batch, committed: the token trees in a command buffer of their own (a retry reuses
    /// them), then the passes. A batch of more than `MAX_DEEP_TOKENS` tokens commits nothing (`deep_end` parses it on
    /// the CPU).
    pub(crate) fn deep_begin(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        lim: ParseLimits,
        scratch: Option<FragScratch>,
    ) -> Result<(TokenTrees, Option<Attempt>, Vec<PendingBatch>), String> {
        let first = ctx.begin_batch()?;
        let trees = encode_token_trees(ctx, &first, tokens)?;
        if tokens.n > max_deep_tokens() || trees_ms(tokens.n) > concorde_gpu::safety::TARGET_MS {
            // The trees' command buffer is dropped uncommitted: nothing runs.
            return Ok((trees, None, vec![]));
        }
        let mut pending = vec![first.commit()];
        let lb = ParseLimits::for_bodies(0, 0, 0).levels;
        match self.deep_attempt(ctx, tokens, entries, &trees, lim, lb, scratch) {
            Ok((att, more)) => {
                pending.extend(more);
                Ok((trees, Some(att), pending))
            }
            // A command buffer over its time (more records than the batch's tokens let one expect): the CPU twin.
            Err(e) if is_fuel(&e) => {
                for p in pending {
                    p.wait()?;
                }
                Ok((trees, None, vec![]))
            }
            Err(e) => Err(e),
        }
    }

    /// Waits for an attempt and retries with larger capacities until one fits (at most 10 retries). A batch too large
    /// for the GPU (`MAX_DEEP_TOKENS`), one whose kernels ran out of fuel or one that needs more body passes than its
    /// command buffers hold is parsed by the CPU twin (`frags::cpu_parse_frags`): the same arena and errors.
    pub(crate) fn deep_end(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        trees: &TokenTrees,
        att: Option<Attempt>,
        pending: Vec<PendingBatch>,
    ) -> Result<(ParseResult, usize), String> {
        let Some(mut att) = att else {
            return self.deep_on_cpu(ctx, tokens, entries, "more tokens than one batch takes (MAX_DEEP_TOKENS)");
        };
        let (mut pending, mut retries) = (pending, 0);
        loop {
            let mut gpu_ms = 0.0;
            let mut err = None;
            for p in pending.drain(..) {
                match p.wait() {
                    Ok(ms) => gpu_ms += ms,
                    Err(e) => err = err.or(Some(e)),
                }
            }
            if let Some(e) = err {
                // A GPU error after running out of fuel (a kernel that ran on what a unit left unwritten) is the fuel.
                if Self::check_fuel(&att.pass, None).is_err() {
                    return self.deep_on_cpu(ctx, tokens, entries, &e);
                }
                return Err(e);
            }
            match self.deep_settle(ctx, tokens, trees, att, gpu_ms, &mut retries) {
                Ok(Ok(r)) => return Ok(r),
                Ok(Err((lim, lb))) => {
                    let (a, p) = self.deep_attempt(ctx, tokens, entries, trees, lim, lb, None)?;
                    (att, pending) = (a, p);
                }
                Err(e) if is_fuel(&e) => return self.deep_on_cpu(ctx, tokens, entries, &e),
                Err(e) => return Err(e),
            }
        }
    }

    /// The CPU twin's parse of a deep batch (`frags::cpu_parse_frags`, the same arena and errors as the GPU's) as a
    /// `ParseResult`, for a batch the GPU does not take (`why`).
    fn deep_on_cpu(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        why: &str,
    ) -> Result<(ParseResult, usize), String> {
        if std::env::var_os("CONCORDE_SYN_FUEL").is_some() {
            eprintln!("[syntax fuel] deep batch of {} tokens on the CPU twin: {why}", tokens.n);
        }
        let t = std::time::Instant::now();
        let n = tokens.n;
        let starts = &tokens.file_start.as_slice()[..tokens.n_files];
        let inp = crate::frags::FragInput {
            kind: &tokens.kind.as_slice()[..n],
            flags: &tokens.flags.as_slice()[..n],
            aux: &tokens.aux.as_slice()[..n],
            starts,
            entries: &entries.as_slice()[..tokens.n_files],
            deep: true,
        };
        let parser = crate::cpu::CpuParser::new(&self.program)?;
        let opts = crate::cpu::CpuOptions::exact();
        let (out, passes) = crate::frags::cpu_parse_frags(&parser, concorde_cpu::shared_pool(), &inp, &opts)?;
        // A unit out of its instruction budget is a grammar that does not end (a runaway), not a syntax error: the
        // twin reports it as an error of the unit, the GPU parse fails on it (`check_fuel`), and so does this one.
        if let Some(e) = out.errors.iter().find(|e| e.message.starts_with(crate::cpu::NO_PROGRESS)) {
            return Err(format!(
                "concorde-syntax: the parser ran out of fuel on the GPU ({why}) and on the CPU twin (unit {}: {})",
                e.unit, e.message
            ));
        }
        let ast = crate::parse::Ast::upload(ctx, &out.ast)?;
        let stats = crate::parse::ParseStats { on_cpu: true, ..Default::default() };
        if std::env::var_os("CONCORDE_SYN_FUEL").is_some() {
            eprintln!("[syntax fuel] the CPU twin parsed it in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        Ok((ParseResult { ast, errors: out.errors, stats, state: None }, passes))
    }

    /// Encodes one attempt (the seeds, the units pass, `deep_passes()` body passes, the queue and the relocation) with
    /// limits `lim` and `lb` levels per body pass into the command buffers of `Layout::buffers` (each one's worst case
    /// within `safety::TARGET_MS`), and commits them. Takes the buffers allocated ahead if they fit (with their
    /// limits: larger capacities do not change the result).
    #[allow(clippy::too_many_arguments)]
    fn deep_attempt(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &GpuBuffer<u32>,
        trees: &TokenTrees,
        lim: ParseLimits,
        lb: usize,
        scratch: Option<FragScratch>,
    ) -> Result<(Attempt, Vec<PendingBatch>), String> {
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
        let Some(groups) = lay.buffers(n, pool.cap, lim.unit_cap) else {
            return Err(format!(
                "{FUEL_ERR} a deep batch's command buffer could take over safety::TARGET_MS ({n} tokens, {} records)",
                pool.cap
            ));
        };
        (pass.path_budget, pass.pool_budget) = (DEEP_PATH, DEEP_UNITS_POOL);
        let inp = Inputs { trees, tokens, lim: &lim };
        let params = self.params(&inp, pool.cap);
        let mut bp = params;
        (bp.split_min, bp.split_big, bp.chunk) = (body.split_min, body.split_big, body.chunk);
        let mut pending = Vec::with_capacity(groups.len());
        for (k, (range, pool_k)) in groups.iter().enumerate() {
            let last = k + 1 == groups.len();
            let b = ctx.begin_batch()?;
            if k > 0 {
                b.bind_pipeline(ctx.pipeline("syn_fuel_arm"));
                b.set_buffer(0, &pass.ctl);
                b.set_bytes(1, &[*pool_k, DEEP_PATH, (k - 1) as u32, 0]);
                b.dispatch_threads(1, 1);
            }
            for p in range.clone() {
                if p == 0 {
                    b.bind_pipeline(ctx.pipeline("syn_frag_seeds"));
                    b.set_buffer(0, &trees.file_tok);
                    b.set_buffer(1, &trees.file_err);
                    b.set_buffer(2, entries);
                    b.set_buffer(3, &pass.uq);
                    b.set_buffer(4, &pass.ctl);
                    b.set_buffer(5, &pass.lvl);
                    b.set_bytes(6, &(tokens.n_files as u32));
                    b.dispatch_threads(tokens.n_files.max(1), 64);
                    let mut lp = params;
                    for level in 0..lay.l0 {
                        lp.level = level as u32;
                        self.encode_level(ctx, &b, &pass, &pool, &inp, level, Some(&lp));
                    }
                    self.encode_level(ctx, &b, &pass, &pool, &inp, lay.end(0), None);
                    continue;
                }
                self.encode_counts(ctx, &b, &pass, &pool, None, 0, n)?;
                encode_queue(ctx, &b, &pass, &pool, lim.unit_cap, false);
                for level in lay.base(p)..lay.end(p) {
                    bp.level = level as u32;
                    self.encode_level(ctx, &b, &pass, &pool, &inp, level, Some(&bp));
                }
                self.encode_level(ctx, &b, &pass, &pool, &inp, lay.end(p), None);
            }
            if last {
                self.encode_counts(ctx, &b, &pass, &pool, None, 0, n)?;
                encode_queue(ctx, &b, &pass, &pool, lim.unit_cap, true);
                self.encode_relocate(ctx, &b, &pass, &pool, &pass.ast, lim.nodes_cap);
            }
            pending.push(b.commit());
        }
        // The pool the last command buffer starts with (`check_fuel` reads what is left of it).
        pass.pool_budget = groups.last().map_or(DEEP_UNITS_POOL, |g| g.1);
        Ok((Attempt { pass, pool, lay, lim }, pending))
    }

    /// The result of a finished attempt (`Ok(Ok(..))`), or the larger limits and body-pass levels to retry with
    /// (`Ok(Err(..))`). A batch that needs more body passes than it holds is a fuel error (`FUEL_ERR`: the CPU twin
    /// parses it), as is one whose kernels ran out of fuel.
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
        let _ = tokens;
        let Attempt { mut pass, pool, lay, mut lim } = att;
        let (passes, mut lb) = (lay.passes, lay.lb);
        // Running out of fuel first: then the capacities below are not what the input needs.
        Self::check_fuel(&pass, Some(gpu_ms))?;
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
        if probe != 0 && ran == passes {
            // Bodies nested deeper than the batch's passes: their passes would be command buffers of a whole pass
            // each, sized for a header parse (`run_pass`). The CPU twin parses the batch.
            return Err(format!("{FUEL_ERR} bodies nested more than {passes} deep"));
        }
        let total = pass.total.as_slice()[0] as usize;
        if total > lim.nodes_cap {
            // Only the arena was too small: the pool and positions are intact, so just scatter again.
            lim.nodes_cap = total + total / 8;
            pass.ast = crate::parse::Ast::alloc(ctx, lim.nodes_cap)?;
            let b = ctx.begin_batch()?;
            pass.arm_fuel();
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
        Ok(Ok((res, ran)))
    }
}

/// The words that start the error of a deep batch the GPU does not finish (out of fuel, too large, nested deeper than
/// its passes): `deep_end` parses it on the CPU twin instead.
pub const FUEL_ERR: &str = "concorde-syntax fuel:";

fn is_fuel(e: &str) -> bool {
    e.starts_with(FUEL_ERR)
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
