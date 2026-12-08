//! Driver of the GPU parser: unit queue, level loop, node pool, relocation into the pre-order arena.
//!
//! One command batch does everything after the token trees: level 0 parses every file (one thread each); units
//! discovered by `SPAWN` (large item lists) are queued and run in the next level, and so on. No CPU round trip
//! happens between levels: dispatch sizes come from a one-thread planning kernel and indirect dispatch.
//! Capacities (units, node pool) are bounded up front; a capacity overflow is detected on the GPU and the driver
//! re-runs the parse with larger capacities (never silently dropping data).

use crate::grammar;
use crate::isa::*;
use crate::program::Program;
use crate::shaderdefs::{self, NONE};
use crate::tree::{TokenInput, TokenTrees};
use eris_gpu::{CommandBatch, GpuBuffer, MetalContext, ops, scan};

/// Largest explicit per-unit stack the driver will retry with before reporting a stack-limit error.
const MAX_STACK_WORDS: usize = 16384;

const KERNELS: &[&str] = &[
    "syn_init_units",
    "syn_parse_plan",
    "syn_parse",
    "syn_arena_plan",
    "syn_relocate",
    "syn_body_flags",
    "syn_body_units",
];
const PARSE_TG: usize = 64;

/// Compiles the parser library. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    scan::register(ctx)?;
    ops::register(ctx)?;
    let header = format!("{}{}", shaderdefs::header(), msl_defs());
    ctx.add_library(
        "eris-syntax/parse",
        &[("header", &header), ("parse.metal", include_str!("../shaders/parse.metal"))],
        KERNELS,
    )
}

fn msl_defs() -> String {
    format!("{}#define PARSE_TG {PARSE_TG}u\n", crate::isa::msl_defs())
}

#[derive(Clone, Debug)]
pub struct ParseLimits {
    pub unit_cap: usize,
    /// Records in the node pool (nodes plus per-unit chunk slack).
    pub pool_cap: usize,
    /// Capacity of the final arena.
    pub nodes_cap: usize,
    /// Words of explicit stack per unit.
    pub stack_words: usize,
    /// Item lists with at least this many tokens become their own unit.
    pub split_min: u32,
    /// Units with at least this many tokens are cut into item-aligned chunks of about `chunk` tokens.
    pub split_big: u32,
    pub chunk: u32,
    pub levels: usize,
}

impl ParseLimits {
    pub fn for_tokens(n_tokens: usize, n_files: usize) -> Self {
        let env = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let split_min = 256;
        let unit_cap = n_files + n_tokens / 64 + 64;
        let nodes_cap = (n_tokens * 3 / 10).max(4096);
        ParseLimits {
            unit_cap,
            pool_cap: nodes_cap + unit_cap * CHUNK as usize,
            nodes_cap,
            stack_words: 128,
            split_min,
            split_big: env("ERIS_SYN_SPLIT_BIG", 128),
            chunk: env("ERIS_SYN_CHUNK", 32),
            levels: 12,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ParseParams {
    n_tokens: u32,
    unit_cap: u32,
    pool_cap: u32,
    stack_words: u32,
    split_min: u32,
    level: u32,
    prog_len: u32,
    sets_len: u32,
    jt_len: u32,
    split_big: u32,
    chunk: u32,
    pad: u32,
    entry_pc: [u32; N_ENTRIES],
}

/// The pre-order AST arena (see `AST.md`). Buffers hold at least `n_nodes` entries.
pub struct Ast {
    pub n_nodes: usize,
    /// `kind | flags << 16`.
    pub head: GpuBuffer<u32>,
    pub parent: GpuBuffer<u32>,
    /// Subtree size in nodes, including the node itself.
    pub size: GpuBuffer<u32>,
    pub tok_lo: GpuBuffer<u32>,
    pub tok_hi: GpuBuffer<u32>,
    pub payload: GpuBuffer<u32>,
}

#[derive(Debug, Clone)]
pub struct ParseError {
    pub unit: usize,
    pub unit_range: (u32, u32),
    pub file: usize,
    pub token: u32,
    pub message: String,
}

#[derive(Debug, Clone, Default)]
pub struct ParseStats {
    pub gpu_ms: f64,
    pub units: usize,
    pub levels_used: usize,
    pub level_bounds: Vec<u32>,
    /// Machine instructions executed per unit (queue order) and the unit's token range.
    pub unit_steps: Vec<(u32, u32, u32)>,
    /// Deepest explicit stack (in words) any unit used.
    pub max_stack_words: u32,
    pub pool_used: usize,
    pub retries: usize,
    pub limits: Option<ParseLimits>,
}

pub struct ParseResult {
    pub ast: Ast,
    pub errors: Vec<ParseError>,
    pub stats: ParseStats,
}

/// A compiled grammar uploaded to the GPU.
pub struct Parser {
    pub program: Program,
    prog: GpuBuffer<u32>,
    sets: GpuBuffer<u32>,
    jt: GpuBuffer<u32>,
}

/// What one parse attempt reads.
#[derive(Clone, Copy)]
struct Inputs<'a> {
    trees: &'a TokenTrees,
    tokens: &'a TokenInput<'a>,
    lim: &'a ParseLimits,
}

struct Pass {
    uq: GpuBuffer<[u32; 4]>,
    ctl: GpuBuffer<u32>,
    lvl: GpuBuffer<u32>,
    args: GpuBuffer<u32>,
    uerr: GpuBuffer<[u32; 2]>,
    ustat: GpuBuffer<[u32; 2]>,
    stack: GpuBuffer<u32>,
    pool: Vec<GpuBuffer<u32>>,
    ncount: GpuBuffer<u32>,
    total: GpuBuffer<u32>,
    arena_args: GpuBuffer<u32>,
    ast: Ast,
}

impl Parser {
    pub fn new(ctx: &MetalContext) -> Result<Parser, String> {
        let program = grammar::build()?;
        if program.len() > 1536 || program.sets.len() > 128 * 4 || program.jump_tables.len() > 32 * 128 {
            return Err(format!(
                "grammar exceeds the threadgroup-resident program limits (instructions {}, sets {}, jump tables {})",
                program.len(),
                program.sets.len() / 4,
                program.jump_tables.len() / 128
            ));
        }
        let prog = ctx.upload_slice(&program.code)?;
        let sets = ctx.upload_slice(&program.sets)?;
        let jt = ctx.upload_slice(&program.jump_tables)?;
        Ok(Parser { program, prog, sets, jt })
    }

    fn alloc(&self, ctx: &MetalContext, tokens: &TokenInput, lim: &ParseLimits) -> Result<Pass, String> {
        let n = tokens.n;
        let mk = || ctx.alloc_buffer::<u32>(lim.nodes_cap);
        let mkp = || ctx.alloc_buffer::<u32>(lim.pool_cap);
        Ok(Pass {
            uq: ctx.alloc_buffer::<[u32; 4]>(lim.unit_cap)?,
            ctl: ctx.alloc_buffer::<u32>(4)?,
            lvl: ctx.alloc_buffer::<u32>(lim.levels + 2)?,
            args: ctx.alloc_buffer::<u32>(3 * (lim.levels + 1))?,
            uerr: ctx.alloc_buffer::<[u32; 2]>(lim.unit_cap)?,
            ustat: ctx.alloc_buffer::<[u32; 2]>(lim.unit_cap)?,
            stack: ctx.alloc_buffer::<u32>(lim.unit_cap * lim.stack_words)?,
            pool: (0..5).map(|_| mkp()).collect::<Result<_, _>>()?,
            ncount: ctx.alloc_buffer::<u32>(n + 1)?,
            total: ctx.alloc_buffer::<u32>(1)?,
            arena_args: ctx.alloc_buffer::<u32>(3)?,
            ast: Ast {
                n_nodes: 0,
                head: mk()?,
                parent: mk()?,
                size: mk()?,
                tok_lo: mk()?,
                tok_hi: mk()?,
                payload: mk()?,
            },
        })
    }

    /// Stage 1: queue the files and run every level of units.
    fn encode_parse(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        p: &Pass,
        inp: &Inputs,
        only_level: Option<usize>,
    ) -> Result<(), String> {
        let Inputs { trees, tokens, lim } = *inp;
        let (nf, ucap, pcap) = (tokens.n_files as u32, lim.unit_cap as u32, lim.pool_cap as u32);
        if only_level.is_none_or(|l| l == usize::MAX) {
            ops::encode_fill_u32(ctx, batch, &p.ncount, tokens.n + 1, 0)?;
            batch.bind_pipeline(ctx.pipeline("syn_init_units"));
            batch.set_buffer(0, &trees.file_tok);
            batch.set_buffer(1, &p.uq);
            batch.set_buffer(2, &p.ctl);
            batch.set_buffer(3, &p.lvl);
            batch.set_buffer(4, &trees.file_err);
            batch.set_bytes(5, &nf);
            batch.dispatch_threads(tokens.n_files.max(1), 64);
            if only_level.is_some() {
                return Ok(());
            }
        }
        let mut params = ParseParams {
            n_tokens: tokens.n as u32,
            unit_cap: ucap,
            pool_cap: pcap,
            stack_words: lim.stack_words as u32,
            split_min: lim.split_min,
            level: 0,
            prog_len: self.program.len() as u32,
            sets_len: self.program.sets.len() as u32,
            jt_len: self.program.jump_tables.len() as u32,
            split_big: lim.split_big,
            chunk: lim.chunk,
            pad: 0,
            entry_pc: self.program.entry_pc,
        };
        for level in 0..=lim.levels {
            if only_level.is_some_and(|l| l != level) {
                continue;
            }
            batch.bind_pipeline(ctx.pipeline("syn_parse_plan"));
            batch.set_buffer(0, &p.lvl);
            batch.set_buffer(1, &p.ctl);
            batch.set_buffer(2, &p.args);
            batch.set_bytes(3, &[level as u32, ucap]);
            batch.dispatch_threads(1, 1);
            if level == lim.levels {
                break;
            }
            params.level = level as u32;
            batch.bind_pipeline(ctx.pipeline("syn_parse"));
            batch.set_buffer(0, &trees.class);
            batch.set_buffer(1, tokens.aux);
            batch.set_buffer(2, &trees.tree_match);
            batch.set_buffer(3, &self.prog);
            batch.set_buffer(4, &self.sets);
            batch.set_buffer(5, &p.uq);
            batch.set_buffer(6, &p.ctl);
            batch.set_buffer(7, &p.stack);
            for (i, b) in p.pool.iter().enumerate() {
                batch.set_buffer(8 + i, b);
            }
            batch.set_buffer(13, &p.ncount);
            batch.set_buffer(14, &p.uerr);
            batch.set_buffer(15, &p.lvl);
            batch.set_buffer(16, &self.jt);
            batch.set_buffer(17, &p.ustat);
            batch.set_bytes(18, &params);
            batch.dispatch_threadgroups_indirect(&p.args, 3 * level, PARSE_TG);
        }
        Ok(())
    }

    /// Stage 2: positions = exclusive scan of per-token node counts, in place.
    fn encode_scan(&self, ctx: &MetalContext, batch: &CommandBatch, p: &Pass, n: usize) -> Result<(), String> {
        scan::encode_scan_u32_total(ctx, batch, &p.ncount, &p.ncount, &p.total, n + 1)
    }

    /// Stage 3: scatter the pool records to their pre-order positions.
    fn encode_relocate(&self, ctx: &MetalContext, batch: &CommandBatch, p: &Pass, lim: &ParseLimits) {
        let pcap = lim.pool_cap as u32;
        let caps = [pcap, lim.nodes_cap as u32];
        batch.bind_pipeline(ctx.pipeline("syn_arena_plan"));
        batch.set_buffer(0, &p.ctl);
        batch.set_buffer(1, &p.arena_args);
        batch.set_bytes(2, &pcap);
        batch.dispatch_threads(1, 1);
        batch.bind_pipeline(ctx.pipeline("syn_relocate"));
        for (i, b) in p.pool.iter().enumerate() {
            batch.set_buffer(i, b);
        }
        batch.set_buffer(5, &p.ncount);
        batch.set_buffer(6, &p.ast.head);
        batch.set_buffer(7, &p.ast.parent);
        batch.set_buffer(8, &p.ast.size);
        batch.set_buffer(9, &p.ast.tok_lo);
        batch.set_buffer(10, &p.ast.tok_hi);
        batch.set_buffer(11, &p.ast.payload);
        batch.set_buffer(12, &p.ctl);
        batch.set_bytes(13, &caps);
        batch.dispatch_threadgroups_indirect(&p.arena_args, 0, 256);
    }

    /// Parses the token stream of `tokens` (already matched in `trees`). Retries with larger capacities when a
    /// bounded resource overflows; parse errors are returned, not raised.
    pub fn parse(
        &self,
        ctx: &MetalContext,
        trees: &TokenTrees,
        tokens: &TokenInput,
        mut lim: ParseLimits,
    ) -> Result<ParseResult, String> {
        let mut retries = 0;
        loop {
            let pass = self.alloc(ctx, tokens, &lim)?;
            let inp = Inputs { trees, tokens, lim: &lim };
            let mut stage_ms = [0.0f64; 3];
            let gpu_ms = if std::env::var_os("ERIS_SYN_PROFILE").is_some() {
                let b = ctx.begin_batch()?;
                self.encode_parse(ctx, &b, &pass, &inp, Some(usize::MAX))?;
                let init_ms = b.commit_and_wait()?;
                let mut per_level = Vec::new();
                for level in 0..lim.levels.min(8) {
                    let b = ctx.begin_batch()?;
                    self.encode_parse(ctx, &b, &pass, &inp, Some(level))?;
                    per_level.push(b.commit_and_wait()?);
                }
                eprintln!("[profile] init {init_ms:.2} ms, per-level parse ms {per_level:.2?}");
                stage_ms[0] = per_level.iter().sum::<f64>() + init_ms;
                let b = ctx.begin_batch()?;
                self.encode_scan(ctx, &b, &pass, tokens.n)?;
                stage_ms[1] = b.commit_and_wait()?;
                let b = ctx.begin_batch()?;
                self.encode_relocate(ctx, &b, &pass, &lim);
                stage_ms[2] = b.commit_and_wait()?;
                eprintln!(
                    "[profile] parse levels {:.2} ms, scan {:.2} ms, relocate {:.2} ms",
                    stage_ms[0], stage_ms[1], stage_ms[2]
                );
                stage_ms.iter().sum()
            } else {
                let b = ctx.begin_batch()?;
                self.encode_parse(ctx, &b, &pass, &inp, None)?;
                self.encode_scan(ctx, &b, &pass, tokens.n)?;
                self.encode_relocate(ctx, &b, &pass, &lim);
                b.commit_and_wait()?
            };
            let ctl = pass.ctl.as_slice();
            let (qtail, chunks) = (ctl[0] as usize, ctl[1] as usize);
            let lvl = pass.lvl.as_slice();
            let leftover = lvl[lim.levels + 1].saturating_sub(lvl[lim.levels]);
            let mut grow = false;
            if chunks * CHUNK as usize > lim.pool_cap {
                lim.pool_cap = ((chunks * CHUNK as usize).next_multiple_of(4096) * 5 / 4).max(lim.pool_cap * 2);
                grow = true;
            }
            if qtail > lim.unit_cap {
                lim.unit_cap = (qtail + qtail / 4 + 64).max(lim.unit_cap * 2);
                grow = true;
            }
            if leftover > 0 {
                lim.levels *= 2;
                grow = true;
            }
            let stack_overflow = pass.uerr.as_slice()[..qtail.min(pass.uerr.len())].iter().any(|e| e[1] == ERR_STACK);
            if stack_overflow && lim.stack_words < MAX_STACK_WORDS {
                lim.stack_words *= 4;
                grow = true;
            }
            let total = pass.total.as_slice()[0] as usize;
            if total > lim.nodes_cap && !grow {
                // Only the arena was too small: the pool and positions are intact, so just scatter again.
                lim.nodes_cap = total + total / 8;
                let mut pass = pass;
                let mk = || ctx.alloc_buffer::<u32>(lim.nodes_cap);
                pass.ast = Ast {
                    n_nodes: 0,
                    head: mk()?,
                    parent: mk()?,
                    size: mk()?,
                    tok_lo: mk()?,
                    tok_hi: mk()?,
                    payload: mk()?,
                };
                let b = ctx.begin_batch()?;
                self.encode_relocate(ctx, &b, &pass, &lim);
                b.commit_and_wait()?;
                return self.finish(pass, trees, qtail, chunks, gpu_ms, retries + 1, lim);
            }
            if grow && retries < 10 {
                retries += 1;
                continue;
            }
            if grow {
                return Err(format!("parser capacities still exceeded after {retries} retries: {lim:?}"));
            }
            return self.finish(pass, trees, qtail, chunks, gpu_ms, retries, lim);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        pass: Pass,
        trees: &TokenTrees,
        qtail: usize,
        chunks: usize,
        gpu_ms: f64,
        retries: usize,
        lim: ParseLimits,
    ) -> Result<ParseResult, String> {
        {
            let lvl = pass.lvl.as_slice();
            let units = qtail;
            let errors = self.collect_errors(&pass, trees, units, &lim);
            let n_nodes = pass.total.as_slice()[0] as usize;
            let mut ast = pass.ast;
            ast.n_nodes = n_nodes;
            let stats = ParseStats {
                gpu_ms,
                units,
                level_bounds: lvl.to_vec(),
                unit_steps: (0..units.min(lim.unit_cap))
                    .map(|u| (pass.ustat.as_slice()[u][0], pass.uq.as_slice()[u][0], pass.uq.as_slice()[u][1]))
                    .collect(),
                max_stack_words: pass.ustat.as_slice()[..units.min(lim.unit_cap)]
                    .iter()
                    .map(|s| s[1])
                    .max()
                    .unwrap_or(0),
                levels_used: (0..=lim.levels).filter(|&l| l < lvl.len() - 1 && lvl[l + 1] > lvl[l]).count(),
                pool_used: chunks * CHUNK as usize,
                retries,
                limits: Some(lim),
            };
            Ok(ParseResult { ast, errors, stats })
        }
    }

    fn collect_errors(&self, pass: &Pass, trees: &TokenTrees, units: usize, lim: &ParseLimits) -> Vec<ParseError> {
        let file_of = |tok: u32| {
            let ft = trees.file_tok.as_slice();
            ft.partition_point(|&s| s <= tok).saturating_sub(1).min(trees.n_files.saturating_sub(1))
        };
        let mut errors = Vec::new();
        for (f, e, balance) in trees.errors() {
            let what = if balance { "unbalanced delimiters" } else { "unmatched or mismatched delimiter" };
            errors.push(ParseError {
                unit: usize::MAX,
                unit_range: (0, 0),
                file: f,
                token: e,
                message: what.to_string(),
            });
        }
        let _ = &pass.uq;
        for (unit, e) in pass.uerr.as_slice()[..units.min(lim.unit_cap)].iter().enumerate() {
            let [pos, code] = *e;
            if pos == NONE {
                continue;
            }
            let message = match code {
                ERR_STACK => format!("parser stack limit of {} words exceeded", lim.stack_words),
                ERR_J => format!("more than {MAX_J} nodes start at one token"),
                ERR_EMPTY_NODE => "internal: node covers no token".to_string(),
                ERR_EOF_NODE => "unexpected end of input".to_string(),
                ERR_SKIPG | ERR_ENTER | ERR_EXIT => "unbalanced or unexpected delimiter".to_string(),
                ERR_SKIPX => "expected an expression".to_string(),
                ERR_POOL | ERR_QUEUE => "internal: capacity overflow".to_string(),
                f if f & 0xFFF0_0000 == ERR_FUEL => {
                    format!("internal: parser made no progress {}", self.program.describe(f & 0xF_FFFF))
                }
                pc => self.program.describe(pc),
            };
            let q = pass.uq.as_slice()[unit];
            errors.push(ParseError { unit, unit_range: (q[0], q[1]), file: file_of(pos), token: pos, message });
        }
        errors.sort_by_key(|e| (e.file, e.token));
        errors
    }
}
