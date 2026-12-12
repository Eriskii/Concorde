//! Driver of the GPU parser: unit queue, level loop, node pool, relocation into the pre-order arena.
//!
//! One command batch does everything after the token trees: level 0 parses every file (one thread each); units
//! discovered by `SPAWN`/`SPLIT*` (large item lists, long statement lists, ...) are queued and run in the next
//! level, and so on. No CPU round trip happens between levels: dispatch sizes come from a one-thread planning
//! kernel and indirect dispatch. Capacities (units, node pool) are bounded up front; a capacity overflow is
//! detected on the GPU and the driver re-runs the parse with larger capacities (never silently dropping data).
//!
//! Bodies are parsed by a second pass over the same machinery (`bodies.rs`): it appends to the node pool of the
//! first pass and relocates everything again, so one arena holds headers and the bodies that were requested.

use crate::grammar;
use crate::isa::*;
use crate::pass::{Inputs, ParseState, Pool};
use crate::program::Program;
use crate::shaderdefs;
use crate::tree::{TokenInput, TokenTrees};
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, ops, scan};

/// Largest explicit per-unit stack the driver will retry with before reporting a stack-limit error. All of
/// rust-src peaks at 93 words; a higher cap only lets pathological nesting run one GPU thread for over a second.
pub(crate) const MAX_STACK_WORDS: usize = 8192;

pub(crate) const KERNELS_PARSE: &[&str] = &["syn_parse"];
pub(crate) const KERNELS_ARENA: &[&str] = &[
    "syn_init_units",
    "syn_body_queue",
    "syn_parse_plan",
    "syn_arena_plan",
    "syn_count_records",
    "syn_rec_pos",
    "syn_relocate",
    "syn_body_flags",
    "syn_body_units",
    "syn_deep_queue",
    "syn_frag_seeds",
    "syn_fuel_arm",
];
pub(crate) const PARSE_TG: usize = 256;

/// Limits the machine program must fit (threadgroup memory holds the program, class sets and jump tables).
pub const PROG_MAX: usize = 2304;
pub const SETS_MAX: usize = 112;
pub const JT_MAX: usize = 40;

/// Compiles the parser libraries. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    scan::register(ctx)?;
    ops::register(ctx)?;
    let header = format!("{}{}{}", shaderdefs::header(), msl_defs(), concorde_gpu::safety::FUEL_MSL);
    ctx.add_library(
        "concorde-syntax/parse",
        &[
            ("header", &header),
            ("parse_look.metal", include_str!("../shaders/parse_look.metal")),
            ("parse_split.metal", include_str!("../shaders/parse_split.metal")),
            ("parse.metal", include_str!("../shaders/parse.metal")),
        ],
        KERNELS_PARSE,
    )?;
    ctx.add_library(
        "concorde-syntax/arena",
        &[("header", &header), ("arena.metal", include_str!("../shaders/arena.metal"))],
        KERNELS_ARENA,
    )
}

pub(crate) fn msl_defs() -> String {
    format!(
        "{}#define PARSE_TG {PARSE_TG}u\n#define PROG_MAX {PROG_MAX}\n#define SETS_MAX {SETS_MAX}\n#define JT_MAX {JT_MAX}\n",
        crate::isa::msl_defs()
    )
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
    /// A stack overflow is retried with 4x the stack while `stack_words` is below this; then it is reported
    /// (`MAX_STACK_WORDS`; tests lower it to reach the report with shallow input).
    pub max_stack_words: usize,
    /// Item lists with at least this many tokens become their own unit.
    pub split_min: u32,
    /// Units with at least this many tokens are cut into item-aligned chunks of about `chunk` tokens (statement
    /// lists, expression lists and match arms use the same two numbers).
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
            // Headroom for the bodies parsed later into the same pool (untouched memory costs nothing).
            pool_cap: nodes_cap + unit_cap * CHUNK as usize + n_tokens,
            nodes_cap,
            stack_words: 128,
            max_stack_words: MAX_STACK_WORDS,
            split_min,
            split_big: env("CONCORDE_SYN_SPLIT_BIG", 128),
            chunk: env("CONCORDE_SYN_CHUNK", 32),
            levels: 12,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ParseParams {
    pub n_tokens: u32,
    pub unit_cap: u32,
    pub pool_cap: u32,
    pub stack_words: u32,
    pub split_min: u32,
    pub level: u32,
    pub prog_len: u32,
    pub sets_len: u32,
    pub jt_len: u32,
    pub split_big: u32,
    pub chunk: u32,
    pub pad: u32,
    pub entry_pc: [u32; N_ENTRIES],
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
    /// Node pool record of each node (the body passes address owners by record).
    pub rec: GpuBuffer<u32>,
}

impl Ast {
    /// The CPU twin's arena in GPU-visible columns (a deep batch the GPU does not finish, `Parser::deep_end`).
    pub(crate) fn upload(ctx: &MetalContext, a: &crate::cpu::CpuAst) -> Result<Ast, String> {
        let n = a.n_nodes;
        let up = |c: &crate::cpu::PageBuf<u32>| {
            let s = &c.as_slice()[..n];
            ctx.upload_slice(if s.is_empty() { &[0u32][..] } else { s })
        };
        Ok(Ast {
            n_nodes: n,
            head: up(&a.head)?,
            parent: up(&a.parent)?,
            size: up(&a.size)?,
            tok_lo: up(&a.tok_lo)?,
            tok_hi: up(&a.tok_hi)?,
            payload: up(&a.payload)?,
            rec: up(&a.rec)?,
        })
    }

    pub(crate) fn alloc(ctx: &MetalContext, cap: usize) -> Result<Ast, String> {
        let mk = || ctx.alloc_buffer::<u32>(cap);
        Ok(Ast {
            n_nodes: 0,
            head: mk()?,
            parent: mk()?,
            size: mk()?,
            tok_lo: mk()?,
            tok_hi: mk()?,
            payload: mk()?,
            rec: mk()?,
        })
    }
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
    /// The CPU twin made this result: a deep batch the GPU does not finish (`deep::MAX_DEEP_TOKENS`, out of fuel).
    pub on_cpu: bool,
}

pub struct ParseResult {
    pub ast: Ast,
    pub errors: Vec<ParseError>,
    pub stats: ParseStats,
    /// Node pool and counts, kept so a later pass can append bodies.
    pub(crate) state: Option<ParseState>,
}

/// A compiled grammar uploaded to the GPU.
pub struct Parser {
    pub program: Program,
    pub(crate) prog: GpuBuffer<u32>,
    pub(crate) sets: GpuBuffer<u32>,
    pub(crate) jt: GpuBuffer<u32>,
}

impl Parser {
    pub fn new(ctx: &MetalContext) -> Result<Parser, String> {
        Self::with_program(ctx, grammar::build()?)
    }

    /// A parser running `program` instead of the grammar (tests: `tests/fuel_bound.rs` runs one that never ends).
    pub fn with_program(ctx: &MetalContext, program: Program) -> Result<Parser, String> {
        if program.len() > PROG_MAX || program.sets.len() > SETS_MAX * 4 || program.jump_tables.len() > JT_MAX * 128 {
            return Err(format!(
                "grammar exceeds the threadgroup-resident program limits (instructions {}/{PROG_MAX}, sets {}/{SETS_MAX}, jump tables {}/{JT_MAX})",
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

    /// Parses the token stream of `tokens` (already matched in `trees`): every file, with function bodies and
    /// initializers left as opaque leaves (see `bodies` to parse those on demand). Retries with larger capacities
    /// when a bounded resource overflows; parse errors are returned, not raised.
    pub fn parse(
        &self,
        ctx: &MetalContext,
        trees: &TokenTrees,
        tokens: &TokenInput,
        lim: ParseLimits,
    ) -> Result<ParseResult, String> {
        self.parse_seeded(ctx, trees, tokens, lim, None)
    }

    /// `parse` with the level-0 units given (`seeds`: one `(tok_lo, tok_hi, NONE, entry)` per file) instead of
    /// derived from the files with entry `ENTRY_FILE` (`frags.rs`).
    pub(crate) fn parse_seeded(
        &self,
        ctx: &MetalContext,
        trees: &TokenTrees,
        tokens: &TokenInput,
        mut lim: ParseLimits,
        seeds: Option<&GpuBuffer<[u32; 4]>>,
    ) -> Result<ParseResult, String> {
        let mut retries = 0;
        loop {
            let pass = self.alloc_pass(ctx, tokens.n, &lim)?;
            let pool = Pool::new(ctx, lim.pool_cap)?;
            let inp = Inputs { trees, tokens, lim: &lim };
            let nf = tokens.n_files as u32;
            let encode_init = |b: &CommandBatch| -> Result<(), String> {
                match seeds {
                    Some(units) => {
                        b.bind_pipeline(ctx.pipeline("syn_body_queue"));
                        b.set_buffer(0, units);
                        b.set_buffer(1, units);
                        b.set_buffer(2, &pass.uq);
                        b.set_buffer(3, &pass.ctl);
                        b.set_buffer(4, &pass.lvl);
                        b.set_bytes(5, &[nf, 0u32]);
                    }
                    None => {
                        b.bind_pipeline(ctx.pipeline("syn_init_units"));
                        b.set_buffer(0, &trees.file_tok);
                        b.set_buffer(1, &pass.uq);
                        b.set_buffer(2, &pass.ctl);
                        b.set_buffer(3, &pass.lvl);
                        b.set_buffer(4, &trees.file_err);
                        b.set_bytes(5, &nf);
                    }
                }
                b.dispatch_threads(tokens.n_files.max(1), 64);
                Ok(())
            };
            let gpu_ms = self.run_pass(ctx, &pass, &pool, &inp, encode_init, None, 0)?;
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
            if stack_overflow && lim.stack_words < lim.max_stack_words {
                lim.stack_words *= 4;
                grow = true;
            }
            let total = pass.total.as_slice()[0] as usize;
            if total > lim.nodes_cap && !grow {
                // Only the arena was too small: the pool and positions are intact, so just scatter again.
                lim.nodes_cap = total + total / 8;
                let mut pass = pass;
                pass.ast = Ast::alloc(ctx, lim.nodes_cap)?;
                let b = ctx.begin_batch()?;
                pass.arm_fuel();
                self.encode_relocate(ctx, &b, &pass, &pool, &pass.ast, lim.nodes_cap);
                b.commit_and_wait()?;
                return self.finish(pass, pool, trees, qtail, chunks, gpu_ms, retries + 1, lim);
            }
            if grow && retries < 10 {
                retries += 1;
                continue;
            }
            if grow {
                return Err(format!("parser capacities still exceeded after {retries} retries: {lim:?}"));
            }
            return self.finish(pass, pool, trees, qtail, chunks, gpu_ms, retries, lim);
        }
    }
}
