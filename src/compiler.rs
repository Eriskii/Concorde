//! Cold-start Metal GPU Rust compiler pipeline.
//!
//! Takes raw UTF-8 Rust source bytes and compiles them completely on the Apple Silicon GPU
//! through flat-array parallel passes into dense, relocated 64-bit register bytecode.

use std::collections::HashMap;
use std::time::Instant;

use crate::bytecode::{
    ERR_NONE, FnCompileResult, FnHeader, LEX_CHUNK_SIZE, SCAN_TG_SIZE, SCAN_U32_BLOCK_ITEMS, Token, error_name,
    fnv1a_32,
};
use crate::metal::{CommandBatch, GpuBuffer, MetalContext};

const SHADER_COMMON: &str = include_str!("shaders/common.metal");
const SHADER_SCAN: &str = include_str!("shaders/scan.metal");
const SHADER_LEXER: &str = include_str!("shaders/lexer.metal");
const SHADER_COMPILER: &str = include_str!("shaders/compiler.metal");

const KERNELS: &[&str] = &[
    "scan_u32_blocks",
    "scan_u32_add_offsets",
    "scan_dfa_blocks",
    "scan_dfa_apply_offsets",
    "lex_chunk_dfa",
    "lex_chunk_count",
    "lex_chunk_emit",
    "brace_depth_deltas",
    "mark_top_level_fns",
    "scatter_fn_starts",
    "extract_fn_headers",
    "compile_functions",
    "extract_code_lens",
    "pack_and_relocate",
];

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct CompileTimings {
    pub upload_ms: f64,
    pub lex_gpu_ms: f64,
    pub lex_wall_ms: f64,
    pub index_gpu_ms: f64,
    pub index_wall_ms: f64,
    pub codegen_gpu_ms: f64,
    pub codegen_wall_ms: f64,
    pub pack_gpu_ms: f64,
    pub pack_wall_ms: f64,
    pub total_gpu_ms: f64,
    pub total_wall_ms: f64,
    pub src_bytes: usize,
    pub num_tokens: usize,
    pub num_fns: usize,
    pub total_insns: usize,
}

#[derive(Debug, Clone)]
pub struct CompiledFn {
    pub name: String,
    pub fn_id: u32,
    pub pc: u32,
    pub code_len: u32,
    pub param_count: u32,
    pub max_regs: u32,
}

#[derive(Debug, Clone)]
pub struct CompiledProgram {
    pub code: Vec<u64>,
    pub functions: Vec<CompiledFn>,
    pub fn_by_name: HashMap<String, usize>,
    pub timings: CompileTimings,
}

#[derive(Debug, Clone)]
pub struct CompileError {
    pub fn_name: String,
    pub code: u32,
    pub message: String,
    pub line: usize,
    pub col: usize,
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "error in `fn {}` at {}:{}: {} (code {})", self.fn_name, self.line, self.col, self.message, self.code)
    }
}

pub struct GpuCompiler {
    ctx: MetalContext,
}

/// Scratch buffers for a 3-level exclusive scan (up to 1B u32 elements or 16M DFA chunks).
#[allow(dead_code)]
struct ScanU32Scratch {
    b1: Option<GpuBuffer<u32>>,
    s1: Option<GpuBuffer<u32>>,
    b2: Option<GpuBuffer<u32>>,
    s2: Option<GpuBuffer<u32>>,
    b3: Option<GpuBuffer<u32>>,
}

#[allow(dead_code)]
struct ScanDfaScratch {
    b1: Option<GpuBuffer<u64>>,
    s1: Option<GpuBuffer<u64>>,
    b2: Option<GpuBuffer<u64>>,
    s2: Option<GpuBuffer<u64>>,
    b3: Option<GpuBuffer<u64>>,
}

impl GpuCompiler {
    pub fn new() -> Result<Self, String> {
        let ctx = MetalContext::new(
            &[
                ("common.metal", SHADER_COMMON),
                ("scan.metal", SHADER_SCAN),
                ("lexer.metal", SHADER_LEXER),
                ("compiler.metal", SHADER_COMPILER),
            ],
            KERNELS,
        )?;
        Ok(Self { ctx })
    }

    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    pub fn has_unified_memory(&self) -> bool {
        self.ctx.has_unified_memory()
    }

    pub fn max_buffer_mb(&self) -> u64 {
        self.ctx.max_buffer_mb()
    }

    /// Encode a multi-level hardware-SIMD exclusive prefix sum for `n` u32 elements.
    /// Returns the scratch buffers (kept alive until command buffer finishes) and the buffer holding
    /// the total sum at index 0 (when `n > 0`).
    fn encode_scan_u32(
        &self,
        batch: &CommandBatch,
        in_buf: &GpuBuffer<u32>,
        out_buf: &GpuBuffer<u32>,
        n: usize,
    ) -> Result<ScanU32Scratch, String> {
        if n == 0 {
            return Ok(ScanU32Scratch { b1: None, s1: None, b2: None, s2: None, b3: None });
        }
        let n_u32 = n as u32;
        let g1 = n.div_ceil(SCAN_U32_BLOCK_ITEMS);
        let b1 = self.ctx.alloc_buffer::<u32>(g1)?;

        let pso_blocks = self.ctx.pipeline("scan_u32_blocks");
        let pso_add = self.ctx.pipeline("scan_u32_add_offsets");

        // Level 1: scan input in 1024-element blocks.
        batch.bind_pipeline(pso_blocks);
        batch.set_buffer(0, in_buf);
        batch.set_buffer(1, out_buf);
        batch.set_buffer(2, &b1);
        batch.set_bytes(3, &n_u32);
        batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

        if g1 == 1 {
            return Ok(ScanU32Scratch { b1: Some(b1), s1: None, b2: None, s2: None, b3: None });
        }

        // Level 2: scan `b1` (g1 elements).
        let g1_u32 = g1 as u32;
        let g2 = g1.div_ceil(SCAN_U32_BLOCK_ITEMS);
        let s1 = self.ctx.alloc_buffer::<u32>(g1)?;
        let b2 = self.ctx.alloc_buffer::<u32>(g2)?;

        batch.bind_pipeline(pso_blocks);
        batch.set_buffer(0, &b1);
        batch.set_buffer(1, &s1);
        batch.set_buffer(2, &b2);
        batch.set_bytes(3, &g1_u32);
        batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

        let mut s2_opt = None;
        let mut b3_opt = None;

        if g2 > 1 {
            // Level 3: scan `b2` (g2 elements; supports up to 1B input items).
            assert!(g2 <= SCAN_U32_BLOCK_ITEMS, "Input exceeds 3-level GPU scan capacity (>1B elements)");
            let g2_u32 = g2 as u32;
            let s2 = self.ctx.alloc_buffer::<u32>(g2)?;
            let b3 = self.ctx.alloc_buffer::<u32>(1)?;

            batch.bind_pipeline(pso_blocks);
            batch.set_buffer(0, &b2);
            batch.set_buffer(1, &s2);
            batch.set_buffer(2, &b3);
            batch.set_bytes(3, &g2_u32);
            batch.dispatch_threadgroups(1, SCAN_TG_SIZE);

            // Propagate Level 3 offsets into Level 2 (`s1`).
            batch.bind_pipeline(pso_add);
            batch.set_buffer(0, &s1);
            batch.set_buffer(1, &s2);
            batch.set_bytes(2, &g1_u32);
            batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

            s2_opt = Some(s2);
            b3_opt = Some(b3);
        }

        // Propagate Level 2 offsets into Level 1 (`out_buf`).
        batch.bind_pipeline(pso_add);
        batch.set_buffer(0, out_buf);
        batch.set_buffer(1, &s1);
        batch.set_bytes(2, &n_u32);
        batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

        Ok(ScanU32Scratch { b1: Some(b1), s1: Some(s1), b2: Some(b2), s2: s2_opt, b3: b3_opt })
    }

    fn scan_u32_total(scratch: &ScanU32Scratch) -> u32 {
        if let Some(ref b3) = scratch.b3 {
            b3.as_slice()[0]
        } else if let Some(ref b2) = scratch.b2 {
            b2.as_slice()[0]
        } else if let Some(ref b1) = scratch.b1 {
            b1.as_slice()[0]
        } else {
            0
        }
    }

    /// Encode a multi-level associative exclusive scan of 16-state DFA transition maps.
    fn encode_scan_dfa(
        &self,
        batch: &CommandBatch,
        in_buf: &GpuBuffer<u64>,
        out_buf: &GpuBuffer<u64>,
        n: usize,
    ) -> Result<ScanDfaScratch, String> {
        if n == 0 {
            return Ok(ScanDfaScratch { b1: None, s1: None, b2: None, s2: None, b3: None });
        }
        let n_u32 = n as u32;
        let g1 = n.div_ceil(SCAN_TG_SIZE);
        let b1 = self.ctx.alloc_buffer::<u64>(g1)?;

        let pso_blocks = self.ctx.pipeline("scan_dfa_blocks");
        let pso_apply = self.ctx.pipeline("scan_dfa_apply_offsets");

        batch.bind_pipeline(pso_blocks);
        batch.set_buffer(0, in_buf);
        batch.set_buffer(1, out_buf);
        batch.set_buffer(2, &b1);
        batch.set_bytes(3, &n_u32);
        batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

        if g1 == 1 {
            return Ok(ScanDfaScratch { b1: Some(b1), s1: None, b2: None, s2: None, b3: None });
        }

        let g1_u32 = g1 as u32;
        let g2 = g1.div_ceil(SCAN_TG_SIZE);
        let s1 = self.ctx.alloc_buffer::<u64>(g1)?;
        let b2 = self.ctx.alloc_buffer::<u64>(g2)?;

        batch.bind_pipeline(pso_blocks);
        batch.set_buffer(0, &b1);
        batch.set_buffer(1, &s1);
        batch.set_buffer(2, &b2);
        batch.set_bytes(3, &g1_u32);
        batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

        let mut s2_opt = None;
        let mut b3_opt = None;

        if g2 > 1 {
            assert!(g2 <= SCAN_TG_SIZE, "Source exceeds 3-level DFA scan capacity (>4GB)");
            let g2_u32 = g2 as u32;
            let s2 = self.ctx.alloc_buffer::<u64>(g2)?;
            let b3 = self.ctx.alloc_buffer::<u64>(1)?;

            batch.bind_pipeline(pso_blocks);
            batch.set_buffer(0, &b2);
            batch.set_buffer(1, &s2);
            batch.set_buffer(2, &b3);
            batch.set_bytes(3, &g2_u32);
            batch.dispatch_threadgroups(1, SCAN_TG_SIZE);

            batch.bind_pipeline(pso_apply);
            batch.set_buffer(0, &s1);
            batch.set_buffer(1, &s2);
            batch.set_bytes(2, &g1_u32);
            batch.dispatch_threadgroups(g2, SCAN_TG_SIZE);

            s2_opt = Some(s2);
            b3_opt = Some(b3);
        }

        batch.bind_pipeline(pso_apply);
        batch.set_buffer(0, out_buf);
        batch.set_buffer(1, &s1);
        batch.set_bytes(2, &n_u32);
        batch.dispatch_threadgroups(g1, SCAN_TG_SIZE);

        Ok(ScanDfaScratch { b1: Some(b1), s1: Some(s1), b2: Some(b2), s2: s2_opt, b3: b3_opt })
    }

    /// Cold-start compile raw Rust source bytes completely on the Metal GPU.
    ///
    /// If `extract_names` is false (benchmark mode), skips constructing per-function CPU `String`
    /// names and HashMap entries so pure cold-compile throughput can be measured cleanly.
    pub fn compile(&self, src: &[u8]) -> Result<CompiledProgram, Vec<CompileError>> {
        self.compile_with_options(src, true)
    }

    pub fn compile_fast_bench(&self, src: &[u8]) -> Result<CompiledProgram, Vec<CompileError>> {
        self.compile_with_options(src, false)
    }

    fn compile_with_options(&self, src: &[u8], extract_names: bool) -> Result<CompiledProgram, Vec<CompileError>> {
        let total_t0 = Instant::now();
        let src_len = src.len();
        if src_len == 0 {
            return Ok(CompiledProgram {
                code: Vec::new(),
                functions: Vec::new(),
                fn_by_name: HashMap::new(),
                timings: CompileTimings {
                    upload_ms: 0.0,
                    lex_gpu_ms: 0.0,
                    lex_wall_ms: 0.0,
                    index_gpu_ms: 0.0,
                    index_wall_ms: 0.0,
                    codegen_gpu_ms: 0.0,
                    codegen_wall_ms: 0.0,
                    pack_gpu_ms: 0.0,
                    pack_wall_ms: 0.0,
                    total_gpu_ms: 0.0,
                    total_wall_ms: 0.0,
                    src_bytes: 0,
                    num_tokens: 0,
                    num_fns: 0,
                    total_insns: 0,
                },
            });
        }

        let err_wrap =
            |msg: String| vec![CompileError { fn_name: "<gpu>".to_string(), code: 99, message: msg, line: 1, col: 1 }];

        // --- Stage 0: Upload source bytes to unified-memory GPU buffer ---
        let up_t0 = Instant::now();
        let src_buf = self.ctx.upload_slice(src).map_err(err_wrap)?;
        let upload_ms = up_t0.elapsed().as_secs_f64() * 1000.0;

        let src_len_u32 = src_len as u32;
        let num_chunks = src_len.div_ceil(LEX_CHUNK_SIZE);
        let num_chunks_u32 = num_chunks as u32;

        // --- Stage 1: GPU Parallel 16-State DFA Lexer (Passes 1A..1D in one batch!) ---
        let lex_t0 = Instant::now();
        let chunk_dfas = self.ctx.alloc_buffer::<u64>(num_chunks).map_err(err_wrap)?;
        let scanned_dfas = self.ctx.alloc_buffer::<u64>(num_chunks).map_err(err_wrap)?;
        let chunk_counts = self.ctx.alloc_buffer::<u32>(num_chunks).map_err(err_wrap)?;
        let chunk_offsets = self.ctx.alloc_buffer::<u32>(num_chunks).map_err(err_wrap)?;

        let batch1 = self.ctx.begin_batch().map_err(err_wrap)?;

        // Pass 1A: Compute per-chunk DFA summary
        batch1.bind_pipeline(self.ctx.pipeline("lex_chunk_dfa"));
        batch1.set_buffer(0, &src_buf);
        batch1.set_buffer(1, &chunk_dfas);
        batch1.set_bytes(2, &src_len_u32);
        batch1.set_bytes(3, &num_chunks_u32);
        batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        // Pass 1B: Associative prefix scan of chunk DFAs
        let _dfa_scratch = self.encode_scan_dfa(&batch1, &chunk_dfas, &scanned_dfas, num_chunks).map_err(err_wrap)?;

        // Pass 1C: Count tokens per chunk
        batch1.bind_pipeline(self.ctx.pipeline("lex_chunk_count"));
        batch1.set_buffer(0, &src_buf);
        batch1.set_buffer(1, &scanned_dfas);
        batch1.set_buffer(2, &chunk_counts);
        batch1.set_bytes(3, &src_len_u32);
        batch1.set_bytes(4, &num_chunks_u32);
        batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        // Pass 1D: Prefix sum chunk counts -> exact token offsets + total_tokens
        let tok_count_scratch =
            self.encode_scan_u32(&batch1, &chunk_counts, &chunk_offsets, num_chunks).map_err(err_wrap)?;

        let lex_gpu_1 = batch1.commit_and_wait().map_err(err_wrap)?;
        let num_tokens = Self::scan_u32_total(&tok_count_scratch) as usize;

        if num_tokens == 0 {
            let lex_wall_ms = lex_t0.elapsed().as_secs_f64() * 1000.0;
            return Ok(CompiledProgram {
                code: Vec::new(),
                functions: Vec::new(),
                fn_by_name: HashMap::new(),
                timings: CompileTimings {
                    upload_ms,
                    lex_gpu_ms: lex_gpu_1,
                    lex_wall_ms,
                    index_gpu_ms: 0.0,
                    index_wall_ms: 0.0,
                    codegen_gpu_ms: 0.0,
                    codegen_wall_ms: 0.0,
                    pack_gpu_ms: 0.0,
                    pack_wall_ms: 0.0,
                    total_gpu_ms: lex_gpu_1,
                    total_wall_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
                    src_bytes: src_len,
                    num_tokens: 0,
                    num_fns: 0,
                    total_insns: 0,
                },
            });
        }

        // --- Pass 1E (Token Emit) + Stage 2A/2B (Brace Depth & Function Discovery) fused in ONE batch! ---
        let tokens_buf = self.ctx.alloc_buffer::<Token>(num_tokens).map_err(err_wrap)?;
        let tok_hi32_buf = self.ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let brace_deltas = self.ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let brace_depth = self.ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let fn_flags = self.ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let fn_indices = self.ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;

        let num_tokens_u32 = num_tokens as u32;
        let idx_t0 = Instant::now();
        let batch2 = self.ctx.begin_batch().map_err(err_wrap)?;

        // Pass 1E: Emit dense tokens
        batch2.bind_pipeline(self.ctx.pipeline("lex_chunk_emit"));
        batch2.set_buffer(0, &src_buf);
        batch2.set_buffer(1, &scanned_dfas);
        batch2.set_buffer(2, &chunk_offsets);
        batch2.set_buffer(3, &tokens_buf);
        batch2.set_buffer(4, &tok_hi32_buf);
        batch2.set_bytes(5, &src_len_u32);
        batch2.set_bytes(6, &num_chunks_u32);
        batch2.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        // Stage 2A: Brace nesting depth prefix sum
        batch2.bind_pipeline(self.ctx.pipeline("brace_depth_deltas"));
        batch2.set_buffer(0, &tokens_buf);
        batch2.set_buffer(1, &brace_deltas);
        batch2.set_bytes(2, &num_tokens_u32);
        batch2.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let _brace_scratch =
            self.encode_scan_u32(&batch2, &brace_deltas, &brace_depth, num_tokens).map_err(err_wrap)?;

        // Stage 2B: Mark top-level `fn` keywords & count total functions
        batch2.bind_pipeline(self.ctx.pipeline("mark_top_level_fns"));
        batch2.set_buffer(0, &tokens_buf);
        batch2.set_buffer(1, &brace_depth);
        batch2.set_buffer(2, &fn_flags);
        batch2.set_bytes(3, &num_tokens_u32);
        batch2.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let fn_count_scratch = self.encode_scan_u32(&batch2, &fn_flags, &fn_indices, num_tokens).map_err(err_wrap)?;

        let batch2_gpu_ms = batch2.commit_and_wait().map_err(err_wrap)?;
        let num_fns = Self::scan_u32_total(&fn_count_scratch) as usize;
        let lex_wall_ms = lex_t0.elapsed().as_secs_f64() * 1000.0;

        if num_fns == 0 {
            return Ok(CompiledProgram {
                code: Vec::new(),
                functions: Vec::new(),
                fn_by_name: HashMap::new(),
                timings: CompileTimings {
                    upload_ms,
                    lex_gpu_ms: lex_gpu_1 + batch2_gpu_ms,
                    lex_wall_ms,
                    index_gpu_ms: 0.0,
                    index_wall_ms: 0.0,
                    codegen_gpu_ms: 0.0,
                    codegen_wall_ms: 0.0,
                    pack_gpu_ms: 0.0,
                    pack_wall_ms: 0.0,
                    total_gpu_ms: lex_gpu_1 + batch2_gpu_ms,
                    total_wall_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
                    src_bytes: src_len,
                    num_tokens,
                    num_fns: 0,
                    total_insns: 0,
                },
            });
        }

        // --- Stage 2C + 2D: Scatter fn starts, extract headers, build GPU symbol hash table & scan scratch caps ---
        let num_fns_u32 = num_fns as u32;
        let sym_cap = (num_fns * 4).next_power_of_two().max(64);
        let sym_mask = (sym_cap - 1) as u32;

        let fn_start_toks = self.ctx.alloc_buffer::<u32>(num_fns).map_err(err_wrap)?;
        let headers_buf = self.ctx.alloc_buffer::<FnHeader>(num_fns).map_err(err_wrap)?;
        let scratch_caps = self.ctx.alloc_buffer::<u32>(num_fns).map_err(err_wrap)?;
        let scratch_offsets = self.ctx.alloc_buffer::<u32>(num_fns).map_err(err_wrap)?;
        let sym_hashes = self.ctx.alloc_zeroed::<u32>(sym_cap).map_err(err_wrap)?;
        let sym_fn_ids = self.ctx.alloc_zeroed::<u32>(sym_cap).map_err(err_wrap)?;

        let batch3 = self.ctx.begin_batch().map_err(err_wrap)?;

        batch3.bind_pipeline(self.ctx.pipeline("scatter_fn_starts"));
        batch3.set_buffer(0, &fn_flags);
        batch3.set_buffer(1, &fn_indices);
        batch3.set_buffer(2, &fn_start_toks);
        batch3.set_bytes(3, &num_tokens_u32);
        batch3.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        batch3.bind_pipeline(self.ctx.pipeline("extract_fn_headers"));
        batch3.set_buffer(0, &tokens_buf);
        batch3.set_buffer(1, &brace_depth);
        batch3.set_buffer(2, &fn_start_toks);
        batch3.set_buffer(3, &headers_buf);
        batch3.set_buffer(4, &scratch_caps);
        batch3.set_buffer(5, &sym_hashes);
        batch3.set_buffer(6, &sym_fn_ids);
        batch3.set_bytes(7, &num_tokens_u32);
        batch3.set_bytes(8, &num_fns_u32);
        batch3.set_bytes(9, &sym_mask);
        batch3.dispatch_threads(num_fns, SCAN_TG_SIZE);

        let scratch_cap_scan =
            self.encode_scan_u32(&batch3, &scratch_caps, &scratch_offsets, num_fns).map_err(err_wrap)?;

        let index_gpu_ms = batch3.commit_and_wait().map_err(err_wrap)?;
        let total_scratch_words = Self::scan_u32_total(&scratch_cap_scan) as usize;
        let index_wall_ms = idx_t0.elapsed().as_secs_f64() * 1000.0;

        // --- Stage 3: Compile ALL functions in parallel on the GPU + scan exact code lengths ---
        let cg_t0 = Instant::now();
        let scratch_code = self.ctx.alloc_buffer::<u64>(total_scratch_words).map_err(err_wrap)?;
        let results_buf = self.ctx.alloc_buffer::<FnCompileResult>(num_fns).map_err(err_wrap)?;
        let code_lens = self.ctx.alloc_buffer::<u32>(num_fns).map_err(err_wrap)?;
        let fn_code_offsets = self.ctx.alloc_buffer::<u32>(num_fns).map_err(err_wrap)?;

        let batch4 = self.ctx.begin_batch().map_err(err_wrap)?;

        batch4.bind_pipeline(self.ctx.pipeline("compile_functions"));
        batch4.set_buffer(0, &tokens_buf);
        batch4.set_buffer(1, &tok_hi32_buf);
        batch4.set_buffer(2, &headers_buf);
        batch4.set_buffer(3, &scratch_offsets);
        batch4.set_buffer(4, &sym_hashes);
        batch4.set_buffer(5, &sym_fn_ids);
        batch4.set_buffer(6, &scratch_code);
        batch4.set_buffer(7, &results_buf);
        batch4.set_bytes(8, &num_fns_u32);
        batch4.set_bytes(9, &sym_mask);
        batch4.dispatch_threads(num_fns, 64);

        batch4.bind_pipeline(self.ctx.pipeline("extract_code_lens"));
        batch4.set_buffer(0, &results_buf);
        batch4.set_buffer(1, &code_lens);
        batch4.set_bytes(2, &num_fns_u32);
        batch4.dispatch_threads(num_fns, SCAN_TG_SIZE);

        let code_len_scan = self.encode_scan_u32(&batch4, &code_lens, &fn_code_offsets, num_fns).map_err(err_wrap)?;

        let codegen_gpu_ms = batch4.commit_and_wait().map_err(err_wrap)?;
        let total_insns = Self::scan_u32_total(&code_len_scan) as usize;
        let codegen_wall_ms = cg_t0.elapsed().as_secs_f64() * 1000.0;

        // Check for any compile errors across all functions (zero-copy read from unified memory).
        let results_slice = results_buf.as_slice();
        let headers_slice = headers_buf.as_slice();
        let tokens_slice = tokens_buf.as_slice();

        let mut errors = Vec::new();
        for (fid, res) in results_slice.iter().enumerate() {
            if res.error_code != ERR_NONE {
                let hdr = headers_slice[fid];
                let name_tok = tokens_slice[hdr.name_tok as usize];
                let fn_name = slice_str(src, name_tok.offset, name_tok.len);
                let err_offset = if (res.error_tok as usize) < tokens_slice.len() {
                    tokens_slice[res.error_tok as usize].offset as usize
                } else {
                    0
                };
                let (line, col) = byte_offset_to_line_col(src, err_offset);
                errors.push(CompileError {
                    fn_name,
                    code: res.error_code,
                    message: error_name(res.error_code).to_string(),
                    line,
                    col,
                });
                if errors.len() >= 16 {
                    break;
                }
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }

        // --- Stage 4: Pack & Relocate ALL instructions in parallel (1 thread = 1 instruction!) ---
        let pack_t0 = Instant::now();
        let final_code_buf = self.ctx.alloc_buffer::<u64>(total_insns).map_err(err_wrap)?;
        let total_insns_u32 = total_insns as u32;

        let batch5 = self.ctx.begin_batch().map_err(err_wrap)?;
        batch5.bind_pipeline(self.ctx.pipeline("pack_and_relocate"));
        batch5.set_buffer(0, &fn_code_offsets);
        batch5.set_buffer(1, &scratch_offsets);
        batch5.set_buffer(2, &scratch_code);
        batch5.set_buffer(3, &final_code_buf);
        batch5.set_bytes(4, &num_fns_u32);
        batch5.set_bytes(5, &total_insns_u32);
        batch5.dispatch_threads(total_insns, SCAN_TG_SIZE);
        let pack_gpu_ms = batch5.commit_and_wait().map_err(err_wrap)?;
        let pack_wall_ms = pack_t0.elapsed().as_secs_f64() * 1000.0;

        let total_wall_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
        let total_gpu_ms = lex_gpu_1 + batch2_gpu_ms + index_gpu_ms + codegen_gpu_ms + pack_gpu_ms;

        // Read final bytecode out of unified memory.
        let code = final_code_buf.as_slice().to_vec();
        let offsets_slice = fn_code_offsets.as_slice();

        let mut functions = Vec::with_capacity(if extract_names { num_fns } else { 0 });
        let mut fn_by_name = HashMap::with_capacity(if extract_names { num_fns } else { 0 });

        if extract_names {
            for fid in 0..num_fns {
                let hdr = headers_slice[fid];
                let name_tok = tokens_slice[hdr.name_tok as usize];
                let name = slice_str(src, name_tok.offset, name_tok.len);
                debug_assert_eq!(fnv1a_32(name.as_bytes()), hdr.name_hash);
                let cf = CompiledFn {
                    name: name.clone(),
                    fn_id: fid as u32,
                    pc: offsets_slice[fid],
                    code_len: results_slice[fid].code_len,
                    param_count: hdr.param_count,
                    max_regs: results_slice[fid].max_regs,
                };
                fn_by_name.insert(name, functions.len());
                functions.push(cf);
            }
        }

        Ok(CompiledProgram {
            code,
            functions,
            fn_by_name,
            timings: CompileTimings {
                upload_ms,
                lex_gpu_ms: lex_gpu_1 + batch2_gpu_ms,
                lex_wall_ms,
                index_gpu_ms,
                index_wall_ms,
                codegen_gpu_ms,
                codegen_wall_ms,
                pack_gpu_ms,
                pack_wall_ms,
                total_gpu_ms,
                total_wall_ms,
                src_bytes: src_len,
                num_tokens,
                num_fns,
                total_insns,
            },
        })
    }

    /// Expose GPU lexing alone for differential testing against a CPU reference lexer.
    pub fn lex_only(&self, src: &[u8]) -> Result<(Vec<Token>, Vec<u32>), String> {
        let src_len = src.len();
        if src_len == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let src_buf = self.ctx.upload_slice(src)?;
        let src_len_u32 = src_len as u32;
        let num_chunks = src_len.div_ceil(LEX_CHUNK_SIZE);
        let num_chunks_u32 = num_chunks as u32;

        let chunk_dfas = self.ctx.alloc_buffer::<u64>(num_chunks)?;
        let scanned_dfas = self.ctx.alloc_buffer::<u64>(num_chunks)?;
        let chunk_counts = self.ctx.alloc_buffer::<u32>(num_chunks)?;
        let chunk_offsets = self.ctx.alloc_buffer::<u32>(num_chunks)?;

        let b1 = self.ctx.begin_batch()?;
        b1.bind_pipeline(self.ctx.pipeline("lex_chunk_dfa"));
        b1.set_buffer(0, &src_buf);
        b1.set_buffer(1, &chunk_dfas);
        b1.set_bytes(2, &src_len_u32);
        b1.set_bytes(3, &num_chunks_u32);
        b1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        let _dfa_s = self.encode_scan_dfa(&b1, &chunk_dfas, &scanned_dfas, num_chunks)?;

        b1.bind_pipeline(self.ctx.pipeline("lex_chunk_count"));
        b1.set_buffer(0, &src_buf);
        b1.set_buffer(1, &scanned_dfas);
        b1.set_buffer(2, &chunk_counts);
        b1.set_bytes(3, &src_len_u32);
        b1.set_bytes(4, &num_chunks_u32);
        b1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        let tok_s = self.encode_scan_u32(&b1, &chunk_counts, &chunk_offsets, num_chunks)?;
        b1.commit_and_wait()?;

        let num_tokens = Self::scan_u32_total(&tok_s) as usize;
        if num_tokens == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let tokens_buf = self.ctx.alloc_buffer::<Token>(num_tokens)?;
        let tok_hi32_buf = self.ctx.alloc_buffer::<u32>(num_tokens)?;

        let b2 = self.ctx.begin_batch()?;
        b2.bind_pipeline(self.ctx.pipeline("lex_chunk_emit"));
        b2.set_buffer(0, &src_buf);
        b2.set_buffer(1, &scanned_dfas);
        b2.set_buffer(2, &chunk_offsets);
        b2.set_buffer(3, &tokens_buf);
        b2.set_buffer(4, &tok_hi32_buf);
        b2.set_bytes(5, &src_len_u32);
        b2.set_bytes(6, &num_chunks_u32);
        b2.dispatch_threads(num_chunks, SCAN_TG_SIZE);
        b2.commit_and_wait()?;

        Ok((tokens_buf.as_slice().to_vec(), tok_hi32_buf.as_slice().to_vec()))
    }
}

fn slice_str(src: &[u8], offset: u32, len: u32) -> String {
    let start = offset as usize;
    let end = (start + len as usize).min(src.len());
    String::from_utf8_lossy(&src[start..end]).into_owned()
}

fn byte_offset_to_line_col(src: &[u8], offset: usize) -> (usize, usize) {
    let end = offset.min(src.len());
    let mut line = 1usize;
    let mut col = 1usize;
    for &b in &src[..end] {
        if b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}
