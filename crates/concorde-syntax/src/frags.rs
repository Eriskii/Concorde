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
        for (i, x) in lo.as_mut_slice().iter_mut().enumerate() {
            *x = i as u32;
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
            if std::env::var_os("CONCORDE_FRAG_TIMING").is_some() {
                eprintln!(
                    "[frags] trees, units pass and nested bodies {:.2} ms wall, gpu {:.2} ms, retries {}, nodes {}, units {}",
                    st.units_pass_ms, res.stats.gpu_ms, res.stats.retries, res.ast.n_nodes, res.stats.units
                );
            }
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

/// The limits of a fragment pass over `n` tokens in `n_units` units.
pub(crate) fn frag_limits(n: usize, n_units: usize) -> ParseLimits {
    let mut lim = ParseLimits::for_tokens(n, n_units);
    // Statement lists nest deeper than item lists: over the 64k units of every std body the deepest stack is 170
    // words (the header pass starts at 128, and an overflow re-runs the whole pass with 4x).
    lim.stack_words = FRAG_STACK_WORDS;
    // Bodies are denser than headers: 0.72 nodes per token over the std bodies (headers: under 0.3). An arena that is
    // too small costs one more relocation.
    lim.nodes_cap = lim.nodes_cap.max(n * 3 / 4 + 1024);
    lim.pool_cap = lim.pool_cap.max(lim.nodes_cap + lim.unit_cap * crate::isa::CHUNK as usize);
    lim
}

/// The CPU twin of `Parser::parse_frags` (the same arena and errors): `parse` with `file_entry`, then (with `deep`)
/// `parse_all_bodies`. `opts.file_entry` is replaced by `inp.entries`.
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
    let out = parser.parse(pool, &toks, &opts)?;
    if !inp.deep {
        return Ok((out, 0));
    }
    parser.parse_all_bodies(pool, &toks, out, &opts)
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
