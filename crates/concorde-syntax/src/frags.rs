//! Fragment passes: parse given token ranges ("units") with given entry points, then every body below them, on the
//! GPU, in one call. This is how a driver parses a batch of function bodies (entry `ENTRY_BODY_BASE`, a block) and
//! initializers (`ENTRY_EXPR`), or macro output (`ENTRY_STMTS`, `ENTRY_PAT`, ...), with no wrapper tokens: each
//! unit is a pseudo-file for delimiter matching, and its level-0 parser unit starts at its entry point instead of
//! `ENTRY_FILE` (`AST.md`, "Fragment units").
//!
//! The kernels are the header pass's and the body pass's, unchanged; only the level-0 units come from the host
//! (`syn_body_queue`). The CPU twin is `cpu_parse_frags`: `CpuParser::parse` with `CpuOptions::file_entry`, then
//! `parse_all_bodies`, which gives the same arena and errors (tested in `tests/frags.rs`). The per-unit budgets are
//! the parser's: an explicit stack of at most `MAX_STACK_WORDS` words and fuel `4096 + 400 * tokens` instructions.

use crate::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool as CpuPool, Tokens};
use crate::parse::{ParseLimits, ParseResult, Parser};
use crate::shaderdefs::NONE;
use crate::tree::{TokenInput, TokenTrees, encode_token_trees};
use concorde_gpu::{GpuBuffer, MetalContext};
use std::time::Instant;

/// Initial explicit stack per unit of a fragment pass (see `parse_frags`).
pub const FRAG_STACK_WORDS: usize = 256;

/// A batch of units: tokens in the lexer's contract (`kind`, `flags`, `aux`), cut at `starts`.
#[derive(Clone, Copy)]
pub struct FragInput<'a> {
    pub kind: &'a [u8],
    pub flags: &'a [u8],
    pub aux: &'a [u32],
    /// First token of each unit, ascending, the first 0; a unit ends where the next one starts (the last at the end).
    pub starts: &'a [u32],
    /// Entry point (`isa::ENTRY_*`) of each unit.
    pub entries: &'a [u32],
    /// Also parse every body, initializer and nested body below the units (`parse_all_bodies`).
    pub deep: bool,
}

impl FragInput<'_> {
    pub fn n(&self) -> usize {
        self.kind.len()
    }

    fn check(&self) -> Result<(), String> {
        let n = self.kind.len();
        if self.flags.len() != n || self.aux.len() != n {
            return Err("parse_frags: token columns differ in length".into());
        }
        if self.starts.len() != self.entries.len() || self.starts.first().is_some_and(|&s| s != 0) {
            return Err("parse_frags: starts and entries must pair up and start at token 0".into());
        }
        if self.starts.windows(2).any(|w| w[0] > w[1]) || self.starts.last().is_some_and(|&s| s as usize > n) {
            return Err("parse_frags: starts must ascend within the tokens".into());
        }
        Ok(())
    }

    /// `starts` plus the end: the pseudo-files (`lo` is the token index, so file boundaries are token indices).
    fn file_start(&self) -> Vec<u32> {
        let mut fs = self.starts.to_vec();
        fs.push(self.kind.len() as u32);
        fs
    }
}

/// Wall-clock milliseconds of the steps of `parse_frags`, and GPU time of the parse passes.
#[derive(Clone, Debug, Default)]
pub struct FragStats {
    pub upload_ms: f64,
    pub trees_ms: f64,
    pub units_pass_ms: f64,
    pub bodies_ms: f64,
    pub body_passes: usize,
    pub gpu_ms: f64,
    pub units: usize,
}

impl Parser {
    /// Parses the units of `inp` (and with `deep` every body below them) on the GPU. Token indices in the result are
    /// relative to the input; parse errors name their unit as `file`. Capacity overflows are retried with larger
    /// capacities, as in `parse`.
    pub fn parse_frags(&self, ctx: &MetalContext, inp: &FragInput) -> Result<(ParseResult, FragStats), String> {
        self.parse_frags_with(ctx, inp, None)
    }

    /// `parse_frags` with the parser's buffers allocated (and made resident) ahead (`Parser::frag_scratch`); used if
    /// they are large enough for `inp`.
    pub fn parse_frags_with(
        &self,
        ctx: &MetalContext,
        inp: &FragInput,
        scratch: Option<crate::deep::FragScratch>,
    ) -> Result<(ParseResult, FragStats), String> {
        inp.check()?;
        let (n, n_units) = (inp.n(), inp.starts.len());
        let mut st = FragStats::default();
        let t = Instant::now();
        let kind = ctx.upload_slice(inp.kind)?;
        let flags = ctx.upload_slice(inp.flags)?;
        let aux = ctx.upload_slice(inp.aux)?;
        let mut lo = ctx.alloc_buffer::<u32>(n.max(1))?;
        if !inp.deep {
            for (i, x) in lo.as_mut_slice().iter_mut().enumerate() {
                *x = i as u32;
            }
        }
        let file_start = ctx.upload_slice(&inp.file_start())?;
        st.upload_ms = ms(t);
        let tokens =
            TokenInput { kind: &kind, flags: &flags, lo: &lo, aux: &aux, n, file_start: &file_start, n_files: n_units };
        let lim = frag_limits(n, n_units);
        if inp.deep {
            // The token trees, the units pass and its nested bodies in one batch (`deep.rs`).
            let t = Instant::now();
            let entries = ctx.upload_slice(inp.entries)?;
            let (res, passes) = self.parse_deep(ctx, &tokens, &entries, lim, scratch)?;
            st.units_pass_ms = ms(t);
            st.gpu_ms += res.stats.gpu_ms;
            st.units = res.stats.units;
            st.body_passes = passes;
            return Ok((res, st));
        }
        let t = Instant::now();
        let (trees, seeds, gpu_ms) = self.frag_trees(ctx, &tokens, inp.entries)?;
        st.gpu_ms += gpu_ms;
        st.trees_ms = ms(t);
        let t = Instant::now();
        let res = self.parse_seeded(ctx, &trees, &tokens, lim, Some(&seeds))?;
        st.units_pass_ms = ms(t);
        st.gpu_ms += res.stats.gpu_ms;
        st.units = res.stats.units;
        Ok((res, st))
    }

    /// The token trees of a fragment batch (a batch of their own) and its level-0 units: each unit from its first
    /// token to its end, at its entry point; a unit whose delimiters do not match is left empty (its token trees are
    /// unusable), like a file of a header pass. Returns the trees, the units and the GPU time.
    pub(crate) fn frag_trees(
        &self,
        ctx: &MetalContext,
        tokens: &TokenInput,
        entries: &[u32],
    ) -> Result<(TokenTrees, GpuBuffer<[u32; 4]>, f64), String> {
        let b = ctx.begin_batch()?;
        let trees = encode_token_trees(ctx, &b, tokens)?;
        let gpu_ms = b.commit_and_wait()?;
        let (ft, fe) = (trees.file_tok.as_slice(), trees.file_err.as_slice());
        let seeds: Vec<[u32; 4]> = (0..tokens.n_files)
            .map(|f| [ft[f], if fe[f] == NONE { ft[f + 1] } else { ft[f] }, NONE, entries[f]])
            .collect();
        let seeds = ctx.upload_slice(&seeds)?;
        Ok((trees, seeds, gpu_ms))
    }
}

/// A deep fragment parse committed to the GPU and not waited for (`Parser::begin_frags`): the calling thread is free
/// until `finish`, which waits, retries with larger capacities if needed (as `parse_frags` does) and returns the same
/// result.
pub struct PendingFrags {
    kind: GpuBuffer<u8>,
    flags: GpuBuffer<u8>,
    lo: GpuBuffer<u32>,
    aux: GpuBuffer<u32>,
    file_start: GpuBuffer<u32>,
    entries: GpuBuffer<u32>,
    n: usize,
    n_units: usize,
    trees: TokenTrees,
    att: Option<crate::deep::Attempt>,
    pending: Vec<concorde_gpu::PendingBatch>,
    st: FragStats,
    t0: Instant,
}

/// The token columns of a fragment batch in GPU-visible memory, for a caller that writes them in place
/// (`Parser::begin_frags_in`) instead of handing slices to be copied.
pub struct FragTokens {
    pub kind: GpuBuffer<u8>,
    pub flags: GpuBuffer<u8>,
    pub aux: GpuBuffer<u32>,
}

impl FragTokens {
    /// Room for `n` tokens (at least one).
    pub fn alloc(ctx: &MetalContext, n: usize) -> Result<FragTokens, String> {
        let n = n.max(1);
        Ok(FragTokens { kind: ctx.alloc_buffer(n)?, flags: ctx.alloc_buffer(n)?, aux: ctx.alloc_buffer(n)? })
    }
}

impl Parser {
    /// The first half of `parse_frags_with` for a deep input: uploads the tokens and commits the batch. `None` when
    /// there is nothing to parse or the input is not deep (`parse_frags_with` does those).
    pub fn begin_frags(
        &self,
        ctx: &MetalContext,
        inp: &FragInput,
        scratch: Option<crate::deep::FragScratch>,
    ) -> Result<Option<PendingFrags>, String> {
        inp.check()?;
        if !inp.deep || inp.n() == 0 || inp.starts.is_empty() {
            return Ok(None);
        }
        let t = Instant::now();
        let toks = FragTokens {
            kind: ctx.upload_slice(inp.kind)?,
            flags: ctx.upload_slice(inp.flags)?,
            aux: ctx.upload_slice(inp.aux)?,
        };
        let upload_ms = ms(t);
        let mut p = self.begin_frags_in(ctx, toks, inp.n(), inp.starts, inp.entries, scratch)?;
        if let Some(p) = p.as_mut() {
            p.st.upload_ms += upload_ms;
        }
        Ok(p)
    }

    /// `begin_frags` over the first `n` tokens of `toks` (written by the caller), cut at `starts` with `entries`.
    pub fn begin_frags_in(
        &self,
        ctx: &MetalContext,
        toks: FragTokens,
        n: usize,
        starts: &[u32],
        entries: &[u32],
        scratch: Option<crate::deep::FragScratch>,
    ) -> Result<Option<PendingFrags>, String> {
        self.begin_frags_after(ctx, toks, n, starts, entries, scratch, None)
    }

    /// `begin_frags_in`, serialized on the GPU after `after` (a buffer written by a prior in-flight batch, such as
    /// `PendingFrags::done_buf`) so Metal does not overlap two heavy fragment parses on the same queue.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_frags_after(
        &self,
        ctx: &MetalContext,
        toks: FragTokens,
        n: usize,
        starts: &[u32],
        entries: &[u32],
        scratch: Option<crate::deep::FragScratch>,
        after: Option<&GpuBuffer<u32>>,
    ) -> Result<Option<PendingFrags>, String> {
        let FragTokens { kind, flags, aux } = toks;
        let inp = FragInput {
            kind: &kind.as_slice()[..n],
            flags: &flags.as_slice()[..n],
            aux: &aux.as_slice()[..n],
            starts,
            entries,
            deep: true,
        };
        inp.check()?;
        if n == 0 || starts.is_empty() {
            return Ok(None);
        }
        let file_start = inp.file_start();
        let n_units = starts.len();
        let mut st = FragStats::default();
        let t = Instant::now();
        // `lo` is populated on the GPU via `ops::encode_iota_u32` at the start of `deep_begin` (avoids faulting and
        // serially filling 1M+ `u32`s on the CPU before commit).
        let lo = ctx.alloc_buffer::<u32>(n)?;
        let file_start = ctx.upload_slice(&file_start)?;
        st.upload_ms = ms(t);
        let t0 = Instant::now();
        let entries = ctx.upload_slice(entries)?;
        let tokens =
            TokenInput { kind: &kind, flags: &flags, lo: &lo, aux: &aux, n, file_start: &file_start, n_files: n_units };
        let (trees, att, pending) = self.deep_begin(ctx, &tokens, &entries, frag_limits(n, n_units), scratch, after)?;
        Ok(Some(PendingFrags { kind, flags, lo, aux, file_start, entries, n, n_units, trees, att, pending, st, t0 }))
    }
}

impl PendingFrags {
    /// A buffer written by this batch's last GPU kernel, for chaining a subsequent `begin_frags_after` call behind it.
    pub fn done_buf(&self) -> Option<&GpuBuffer<u32>> {
        self.att.as_ref().map(|a| a.done_buf())
    }
    /// Waits for the batch (and its retries, if any) and returns what `parse_frags_with` would have; `units_pass_ms`
    /// is the wall time since the commit.
    pub fn finish(self, parser: &Parser, ctx: &MetalContext) -> Result<(ParseResult, FragStats), String> {
        let PendingFrags { kind, flags, lo, aux, file_start, entries, n, n_units, trees, att, pending, mut st, t0 } =
            self;
        let tokens =
            TokenInput { kind: &kind, flags: &flags, lo: &lo, aux: &aux, n, file_start: &file_start, n_files: n_units };
        let (res, passes) = parser.deep_end(ctx, &tokens, &entries, &trees, att, pending)?;
        st.units_pass_ms = ms(t0);
        st.gpu_ms += res.stats.gpu_ms;
        st.units = res.stats.units;
        st.body_passes = passes;
        Ok((res, st))
    }
}

/// The limits of a fragment pass over `n` tokens in `n_units` units.
pub(crate) fn frag_limits(n: usize, n_units: usize) -> ParseLimits {
    let mut lim = ParseLimits::for_tokens(n, n_units);
    // Statement lists nest deeper than item lists: over the 64k units of every std body the deepest stack is 170
    // words (the header pass starts at 128, and an overflow re-runs the whole pass with 4x).
    lim.stack_words = FRAG_STACK_WORDS;
    // Bodies are denser than headers: ~0.72–0.80 nodes per token over std / deferred bodies (headers: under 0.3).
    // Sizing at 7/8 avoids an overflow re-relocation command buffer on dense deferred template bodies.
    lim.nodes_cap = lim.nodes_cap.max(n * 7 / 8 + 1024);
    lim.pool_cap = lim.pool_cap.max(lim.nodes_cap + lim.unit_cap * crate::isa::CHUNK as usize);
    lim
}

/// The CPU twin of `Parser::parse_frags` (the same arena and errors): `parse` with `file_entry`, or with `deep`
/// `parse_deep` (`parse`, then `parse_all_bodies`). `opts.file_entry` is replaced by `inp.entries`.
pub fn cpu_parse_frags(
    parser: &CpuParser,
    pool: &CpuPool,
    inp: &FragInput,
    opts: &CpuOptions,
) -> Result<(CpuSyntax, usize), String> {
    inp.check()?;
    let n = inp.n();
    let lo: Vec<u32> = (0..n as u32).collect();
    let fs = inp.file_start();
    let toks = Tokens { kind: inp.kind, flags: inp.flags, lo: &lo, aux: inp.aux, file_start: &fs };
    let opts = CpuOptions { file_entry: inp.entries.to_vec(), ..opts.clone() };
    if !inp.deep {
        return Ok((parser.parse(pool, &toks, &opts)?, 0));
    }
    parser.parse_deep(pool, &toks, &opts)
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
