//! Host side of the lexer: allocates buffers and encodes the kernel sequence.
//!
//! Design. rustc_lexer is a serial automaton with two non-regular parts (nested block comments and raw strings),
//! but between tokens it has no state at all, and a newline ends every construct except strings, block comments,
//! raw strings and a few char literals. So each file is cut into chunks that start just after a newline, about
//! `chunk_bytes` apart, and chunks are lexed in parallel:
//!
//! 1. `lex_main` mode STARTS picks the chunk boundaries (the last newline of every window).
//! 2. COUNT lexes every chunk assuming it starts in a clean state, counting tokens and recording the exit state
//!    (clean, or inside a string / block comment (with depth) / raw string (with hash count) / char literal).
//! 3. CHAIN fixes the chunks that truly start inside a construct that crossed in. Only the chunks after a chunk
//!    with a non-clean exit need it (found through a bitmap); each is recounted from its true entry state.
//! 4. A scan of the per-chunk counts gives every chunk's first token index (`lex_scan_tg`).
//! 5. EMIT lexes every chunk again from its true entry state, writing tokens at their final positions. A token
//!    that crossed into the chunk is completed and written by the chunk where it ends.
//! 6. Interning: a hash table with full byte comparison; ids are the pre-seeded ones, then the rank of the first
//!    occurrence (found with a per-range count and a short scan), so they do not depend on thread timing.
//!
//! Everything is one command buffer: buffers are sized by the worst case (tokens never outnumber bytes), counts
//! stay on the GPU, and dispatches are sized by indirect arguments.

use concorde_gpu::{CommandBatch, GpuBuffer, LibrarySpec, MetalContext};

use crate::output::LexOutput;
use crate::slots::{CHUNK_BYTES, slot_table};
use crate::stages::{RANGE, Run, STAGES};
use crate::sym;
use crate::unicode::CLASS_TABLE;

const TOKEN_DEFS: &str = include_str!("../shaders/token_defs.h");
const LEX_SOURCES: &[(&str, &str)] = &[
    ("token_defs.h", TOKEN_DEFS),
    ("lex_util.metal", include_str!("../shaders/lex_util.metal")),
    ("lex_scan.metal", include_str!("../shaders/lex_scan.metal")),
    ("lex_token.metal", include_str!("../shaders/lex_token.metal")),
    ("lex_range.metal", include_str!("../shaders/lex_range.metal")),
    ("lex_kernels.metal", include_str!("../shaders/lex_kernels.metal")),
    ("lex_misc.metal", include_str!("../shaders/lex_misc.metal")),
];
/// Kernels of the token library.
pub const LEX_KERNELS: &[&str] = &["lex_main", "lex_scan_tg", "lex_plan"];

const INTERN_PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\nconstant uint NONE = 0xFFFFFFFFu;\n";
const INTERN_SOURCES: &[(&str, &str)] = &[
    ("token_defs.h", TOKEN_DEFS),
    ("prelude", INTERN_PRELUDE),
    ("intern.metal", include_str!("../shaders/intern.metal")),
];
/// Kernels of the symbol interning library.
pub const INTERN_KERNELS: &[&str] =
    &["lex_tab_init", "lex_preseed", "lex_intern_insert", "lex_rank_count", "lex_rank_assign", "lex_intern_final"];

/// Specs of the lexer's two libraries, for callers that declare and prewarm many crates' libraries together.
pub fn specs() -> [LibrarySpec<'static>; 2] {
    [
        LibrarySpec { label: "concorde-lex/lex", sources: LEX_SOURCES, kernels: LEX_KERNELS },
        LibrarySpec { label: "concorde-lex/intern", sources: INTERN_SOURCES, kernels: INTERN_KERNELS },
    ]
}

/// GPU time of one stage when run in its own command buffer (see `Lexer::lex_staged`).
#[derive(Debug, Clone)]
pub struct StageTime {
    pub name: &'static str,
    pub gpu_ms: f64,
}

/// Sizes of the buffers whose needed size is only known after lexing. The defaults are generous for real Rust
/// code (the rust-src library averages 6 bytes per token and 1 distinct symbol per 800 bytes); a lex that does not
/// fit reports it through `LexOutput::check` and is rerun with larger limits. Allocation size matters: the cost of
/// the buffers is paid whether or not they are filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LexLimits {
    /// Capacity of the token buffers, in tokens.
    pub token_capacity: usize,
    /// Slots of the symbol hash table (a power of two); it holds up to three quarters of that many symbols.
    pub symbol_table_capacity: usize,
}

/// Maximum source size and slot count for a single GPU lexer command buffer (keeps total GPU throughput well under
/// `concorde_gpu::safety::TARGET_MS`); larger inputs fall back to the CPU twin in `lex_blocking`.
const MAX_GPU_SRC_BYTES: usize = 64 << 20;
const MAX_GPU_SLOTS: usize = 4 << 20;
const MAX_SYMBOL_TABLE_CAP: usize = 1 << 24;
const GPU_BOUND_ERR: &str = "GPU lexer batch bound exceeded";

impl LexLimits {
    /// Default limits for `n_src` source bytes: one token per 4 bytes, one table slot per 32 bytes.
    pub fn for_source(n_src: usize) -> Self {
        Self {
            token_capacity: (n_src / 4).max(4096),
            symbol_table_capacity: (n_src / 32).next_power_of_two().max(4096),
        }
    }

    /// The limits after an overflow: room for the tokens that were counted, and an 8 times larger table (capped).
    pub fn grown(self, needed_tokens: Option<usize>, symbol_overflow: bool) -> Self {
        Self {
            token_capacity: needed_tokens.map_or(self.token_capacity, |n| n + n / 8 + 4096),
            symbol_table_capacity: if symbol_overflow {
                (self.symbol_table_capacity * 8).min(MAX_SYMBOL_TABLE_CAP)
            } else {
                self.symbol_table_capacity
            },
        }
    }
}

/// The lexer's pipelines and constant tables, for one `MetalContext`.
pub struct Lexer {
    pub(crate) unicode: GpuBuffer<u8>,
    pub(crate) pre_text: GpuBuffer<u8>,
    pub(crate) pre_off: GpuBuffer<u32>,
    chunk_bytes: u32,
}

impl Lexer {
    /// Compiles the lexer libraries into `ctx` (once; later calls reuse them) and uploads the constant tables.
    pub fn new(ctx: &mut MetalContext) -> Result<Self, String> {
        Self::with_chunk_bytes(ctx, CHUNK_BYTES)
    }

    /// Like `new` with a custom chunk size in bytes (at least 1). Output does not depend on it; tests use tiny
    /// chunks to exercise tokens that cross chunk boundaries.
    pub fn with_chunk_bytes(ctx: &mut MetalContext, chunk_bytes: u32) -> Result<Self, String> {
        // Declare lazily, then build both libraries in parallel (a no-op if already built).
        ctx.add_libraries(&specs())?;
        let mut text = Vec::new();
        let mut off = vec![0u32];
        for s in sym::PRESEEDED {
            text.extend_from_slice(s.as_bytes());
            off.push(text.len() as u32);
        }
        Ok(Self {
            unicode: ctx.upload_slice(CLASS_TABLE)?,
            pre_text: ctx.upload_slice(&text)?,
            pre_off: ctx.upload_slice(&off)?,
            chunk_bytes: chunk_bytes.clamp(1, 4096),
        })
    }

    /// Encodes the whole lexer (tokens, then symbols) into `batch`. `src` holds the files back to back and
    /// `file_start` has one more entry than there are files. Returns the output buffers; the batch must complete
    /// before they are read.
    pub fn encode(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        src: &GpuBuffer<u8>,
        file_start: &[u32],
    ) -> Result<LexOutput, String> {
        let limits = LexLimits::for_source(file_start.last().copied().unwrap_or(0) as usize);
        self.encode_with(ctx, batch, src, file_start, limits)
    }

    /// `encode` with explicit buffer limits.
    pub fn encode_with(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        src: &GpuBuffer<u8>,
        file_start: &[u32],
        limits: LexLimits,
    ) -> Result<LexOutput, String> {
        let run = self.prepare(ctx, src, file_start, limits)?;
        for stage in STAGES {
            run.encode_stage(ctx, batch, stage)?;
        }
        Ok(run.into_output())
    }

    /// Lexes in its own command buffer and waits for it, rerunning with larger limits if a buffer overflowed or
    /// falling back to the byte-identical CPU twin if a GPU safety bound was exceeded. Returns the checked output and
    /// the GPU time of the final run in milliseconds.
    pub fn lex_blocking(
        &self,
        ctx: &MetalContext,
        src: &GpuBuffer<u8>,
        file_start: &[u32],
    ) -> Result<(LexOutput, f64), String> {
        let n_src = file_start.last().copied().unwrap_or(0) as usize;
        if n_src > MAX_GPU_SRC_BYTES {
            return self.lex_on_cpu(ctx, src, file_start);
        }
        let mut limits = LexLimits::for_source(n_src);
        let mut retries = 0usize;
        loop {
            let batch = ctx.begin_batch()?;
            let out = match self.encode_with(ctx, &batch, src, file_start, limits) {
                Ok(out) => out,
                Err(e) if e == GPU_BOUND_ERR => return self.lex_on_cpu(ctx, src, file_start),
                Err(e) => return Err(e),
            };
            let gpu_ms = batch.commit_and_wait()?;
            match out.check() {
                Ok(()) => return Ok((out, gpu_ms)),
                Err(e) => {
                    if out.fuel_exhausted() {
                        return self.lex_on_cpu(ctx, src, file_start);
                    }
                    let grown = limits.grown(out.token_overflow(), out.symbol_overflow());
                    if grown == limits || retries >= 4 {
                        if out.symbol_overflow() {
                            return self.lex_on_cpu(ctx, src, file_start);
                        }
                        return Err(e);
                    }
                    retries += 1;
                    limits = grown;
                }
            }
        }
    }

    fn lex_on_cpu(
        &self,
        ctx: &MetalContext,
        src: &GpuBuffer<u8>,
        file_start: &[u32],
    ) -> Result<(LexOutput, f64), String> {
        static CPU_TWIN: std::sync::OnceLock<crate::cpu::CpuLexer> = std::sync::OnceLock::new();
        let n_src = file_start.last().copied().unwrap_or(0) as usize;
        let cpu = CPU_TWIN.get_or_init(|| crate::cpu::CpuLexer::new(0)).lex_blocking(&src.as_slice()[..n_src], file_start)?;
        let out = LexOutput::from_columns(
            ctx.upload_slice(cpu.kind())?,
            ctx.upload_slice(cpu.flags())?,
            ctx.upload_slice(cpu.lo())?,
            ctx.upload_slice(cpu.hi())?,
            ctx.upload_slice(cpu.aux())?,
            ctx.upload_slice(&[cpu.token_count() as u32])?,
            ctx.upload_slice(cpu.sym_lo())?,
            ctx.upload_slice(cpu.sym_hi())?,
            ctx.upload_slice(&cpu.status())?,
        );
        Ok((out, 0.0))
    }

    /// Like `encode`, but runs every stage in its own command buffer and reports each one's GPU time. For
    /// per-kernel breakdowns; the sum is a little above one fused batch because stages no longer overlap at their
    /// edges.
    pub fn lex_staged(
        &self,
        ctx: &MetalContext,
        src: &GpuBuffer<u8>,
        file_start: &[u32],
    ) -> Result<(LexOutput, Vec<StageTime>), String> {
        let limits = LexLimits::for_source(file_start.last().copied().unwrap_or(0) as usize);
        let run = self.prepare(ctx, src, file_start, limits)?;
        let mut times = Vec::new();
        for stage in STAGES {
            let batch = ctx.begin_batch()?;
            run.encode_stage(ctx, &batch, stage)?;
            times.push(StageTime { name: stage.name(), gpu_ms: batch.commit_and_wait()? });
        }
        Ok((run.into_output(), times))
    }

    fn prepare<'a>(
        &'a self,
        ctx: &MetalContext,
        src: &'a GpuBuffer<u8>,
        file_start: &[u32],
        limits: LexLimits,
    ) -> Result<Run<'a>, String> {
        crate::cpu::check_input(src.len(), file_start)?;
        let n_src = *file_start.last().unwrap() as usize;
        if n_src > MAX_GPU_SRC_BYTES {
            return Err(GPU_BOUND_ERR.into());
        }
        let n_files = file_start.len() - 1;
        let slot_lo = slot_table(file_start, self.chunk_bytes);
        let n_slots = *slot_lo.last().unwrap() as usize;
        if n_slots > MAX_GPU_SLOTS {
            return Err(GPU_BOUND_ERR.into());
        }
        let cap = limits.symbol_table_capacity.next_power_of_two().max(1024);
        let tok = limits.token_capacity.max(1);
        let n_ranges = tok.div_ceil(RANGE as usize) + 1;
        let params = [n_files as u32, n_slots as u32, self.chunk_bytes, n_src as u32, tok as u32];
        Ok(Run {
            lexer: self,
            src,
            n_files,
            n_slots,
            cap,
            file_start: ctx.upload_slice(file_start)?,
            slot_lo: ctx.upload_slice(&slot_lo)?,
            params: ctx.upload_slice(&params)?,
            slot_s: ctx.alloc_buffer(n_slots)?,
            slot_ce: ctx.alloc_buffer(n_slots)?,
            slot_cnt: ctx.alloc_buffer(n_slots)?,
            p1_exit: ctx.alloc_buffer(n_slots * 4)?,
            entry: ctx.alloc_buffer(n_slots * 4)?,
            bad: ctx.alloc_zeroed(n_slots.div_ceil(32))?,
            plan: ctx.alloc_buffer(6)?,
            tab_ref: ctx.alloc_buffer(cap)?,
            tab_first: ctx.alloc_buffer(cap)?,
            tab_id: ctx.alloc_buffer(cap)?,
            tok_slot: ctx.alloc_buffer(tok)?,
            range_cnt: ctx.alloc_buffer(n_ranges)?,
            out: LexOutput {
                kind: ctx.alloc_buffer(tok)?,
                flags: ctx.alloc_buffer(tok)?,
                lo: ctx.alloc_buffer(tok)?,
                hi: ctx.alloc_buffer(tok)?,
                aux: ctx.alloc_buffer(tok)?,
                n_tokens: ctx.alloc_zeroed(1)?,
                sym_lo: ctx.alloc_buffer(sym::FIRST_DYNAMIC as usize + cap)?,
                sym_hi: ctx.alloc_buffer(sym::FIRST_DYNAMIC as usize + cap)?,
                status: ctx.alloc_zeroed(4)?,
                token_capacity: tok,
                symbol_table_capacity: cap,
                keep: Vec::new(),
            },
        })
    }
}
