//! Unified cold-start Metal GPU Rust compiler pipeline.
//!
//! Combines all Milestone 1–3 GPU tracks inside a single shared `MetalContext` over Apple Silicon
//! unified memory (`StorageModeShared`):
//!   - Track 3A — Multi-file crate loader (`mod`/`use`), `macro_rules!`/`println!`/`vec!`, stdlib prelude
//!   - Track 4  — 263M LOC/s SWAR/LUT 16-state DFA GPU Lexer (`lex_chunk_*` & `lex_fast_*`)
//!   - Track 2  — GPU Generics & Prefix-Sum/Gather Monomorphizer (`mono_*`)
//!   - Track 3D — GPU Datalog Polonius-Style NLL Borrow Checker (`bck_*`)
//!   - Track 1/3B — Extensible GPU Frontend (`fe_*`: structs, traits, enums, match, tuples, slices,
//!                  `&str` + `.rodata`, arrays, refs, `impl`, `if let`/`while let`, `?`, closures, Union-Find)
//!   - Track 3C — 3-Pass GPU Native Apple Silicon ARM64 Backend (`arm64_*`) + `MAP_JIT` + Zero-Linker Mach-O Emitter

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::arm64::{ARM64_KERNELS, Arm64Backend, Arm64Binary, SHADER_ARM64};
use crate::borrowck::{BORROWCK_KERNELS, GpuBorrowChecker, SHADER_BORROWCK};
use crate::bytecode::{
    ERR_MACRO_ERROR, ERR_NONE, FnCompileResult, FnHeader, LEX_CHUNK_SIZE, SCAN_TG_SIZE, Token, error_name, fnv1a_32,
};
use crate::frontend::{FRONTEND_KERNELS, GpuFrontend, SHADER_FRONTEND};
use crate::generics::{GENERICS_KERNELS, GpuMonomorphizer, SHADER_GENERICS};
use crate::ir::FrontendOutput;
use crate::lexer_fast::{self, FAST_LEX_KERNELS, LEGACY_LEX_KERNELS};
use crate::macho::{self, MachoStats};
use crate::metal::MetalContext;
use crate::modules::{self, MODULES_KERNELS, SHADER_MODULES};
use crate::opt::{self, OPT_KERNELS, OPT_SHADER_SRC};
use crate::scan::{SCAN_KERNELS, encode_scan_dfa, encode_scan_u32, scan_u32_total};
use crate::{SHADER_COMMON, SHADER_COMPILER, SHADER_LEXER, SHADER_SCAN};

const SCALAR_KERNELS: &[&str] = &[
    "brace_depth_deltas",
    "mark_top_level_fns",
    "scatter_fn_starts",
    "extract_fn_headers",
    "compile_functions",
    "extract_code_lens",
    "pack_and_relocate",
];

#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    pub run_preprocess: bool,
    pub run_borrowck: bool,
    pub run_opt: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self { run_preprocess: true, run_borrowck: true, run_opt: true }
    }
}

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
    pub rodata: Vec<u8>,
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

impl GpuCompiler {
    /// Initialize one unified Metal GPU context containing ALL compiler tracks, compiled as
    /// modular per-stage MSL libraries (fast compilation, zero cross-stage AIR bloat).
    pub fn new() -> Result<Self, String> {
        let mut ctx = MetalContext::empty()?;

        ctx.add_library("scan", &[("common.metal", SHADER_COMMON), ("scan.metal", SHADER_SCAN)], SCAN_KERNELS)?;

        let mut lex_kernels = Vec::with_capacity(FAST_LEX_KERNELS.len() + LEGACY_LEX_KERNELS.len());
        lex_kernels.extend_from_slice(FAST_LEX_KERNELS);
        lex_kernels.extend_from_slice(LEGACY_LEX_KERNELS);
        ctx.add_library("lexer", &[("common.metal", SHADER_COMMON), ("lexer.metal", SHADER_LEXER)], &lex_kernels)?;

        ctx.add_library(
            "modules",
            &[("common.metal", SHADER_COMMON), ("modules.metal", SHADER_MODULES)],
            MODULES_KERNELS,
        )?;

        ctx.add_library(
            "generics",
            &[("common.metal", SHADER_COMMON), ("generics.metal", SHADER_GENERICS)],
            GENERICS_KERNELS,
        )?;

        ctx.add_library(
            "borrowck",
            &[("common.metal", SHADER_COMMON), ("borrowck.metal", SHADER_BORROWCK)],
            BORROWCK_KERNELS,
        )?;

        ctx.add_library(
            "scalar",
            &[("common.metal", SHADER_COMMON), ("compiler.metal", SHADER_COMPILER)],
            SCALAR_KERNELS,
        )?;

        ctx.add_library("arm64", &[("common.metal", SHADER_COMMON), ("arm64.metal", SHADER_ARM64)], ARM64_KERNELS)?;

        ctx.add_library("opt", &[("common.metal", SHADER_COMMON), ("opt.metal", OPT_SHADER_SRC)], OPT_KERNELS)?;

        ctx.add_library(
            "frontend",
            &[("common.metal", SHADER_COMMON), ("frontend.metal", SHADER_FRONTEND)],
            FRONTEND_KERNELS,
        )?;

        Ok(Self { ctx })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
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

    /// Full Milestone 3 GPU Pipeline (preprocess + lex + monomorphize + borrowck + frontend -> MIR).
    pub fn compile_rust(&self, src: &[u8]) -> Result<CompiledProgram, Vec<CompileError>> {
        self.compile_rust_with_opts(src, CompileOptions::default())
    }

    /// Full Milestone 3 GPU Pipeline with configurable preprocessing and GPU Polonius borrowck.
    pub fn compile_rust_with_opts(
        &self,
        src: &[u8],
        opts: CompileOptions,
    ) -> Result<CompiledProgram, Vec<CompileError>> {
        let wall_t0 = Instant::now();
        let err_wrap =
            |msg: String| vec![CompileError { fn_name: "<gpu>".to_string(), code: 99, message: msg, line: 1, col: 1 }];

        let owned_prepared: String;
        let copy_type_hashes: Vec<u32>;
        let effective_src: &[u8] = if opts.run_preprocess {
            let src_str = std::str::from_utf8(src).map_err(|e| {
                vec![CompileError {
                    fn_name: "<utf8>".to_string(),
                    code: ERR_MACRO_ERROR,
                    message: format!("invalid UTF-8 source: {}", e),
                    line: 1,
                    col: 1,
                }]
            })?;
            let (prep, cp_hashes) = modules::preprocess_source_with_meta(src_str).map_err(|msg| {
                vec![CompileError {
                    fn_name: "<preprocess>".to_string(),
                    code: ERR_MACRO_ERROR,
                    message: msg,
                    line: 1,
                    col: 1,
                }]
            })?;
            owned_prepared = prep;
            copy_type_hashes = cp_hashes;
            owned_prepared.as_bytes()
        } else {
            copy_type_hashes = Vec::new();
            src
        };

        let lex_t0 = Instant::now();
        let lex_out = lexer_fast::lex_legacy(&self.ctx, effective_src).map_err(err_wrap)?;
        let lex_wall_ms = lex_t0.elapsed().as_secs_f64() * 1000.0;

        if lex_out.num_tokens == 0 {
            return Ok(empty_program(effective_src.len(), lex_out.gpu_ms, lex_wall_ms, wall_t0));
        }

        // Compute brace depth once and run GPU Generics Monomorphizer (fast-path when 0 generic defs).
        let (brace_depth, bd_ms) =
            GpuMonomorphizer::compute_brace_depth(&self.ctx, &lex_out.tokens).map_err(err_wrap)?;
        let mono = GpuMonomorphizer::monomorphize_with_ctx(
            &self.ctx,
            effective_src,
            &lex_out.tokens,
            &lex_out.tok_hi32,
            &brace_depth,
        )
        .map_err(err_wrap)?;

        // Run GPU Datalog Polonius Borrow Checker on the monomorphized token stream.
        let mut bck_gpu_ms = 0.0;
        if opts.run_borrowck {
            let bck = if mono.num_generic_defs == 0 {
                GpuBorrowChecker::check_tokens_with_copy_types_on_ctx(
                    &self.ctx,
                    effective_src,
                    &mono.tokens,
                    &brace_depth,
                    &copy_type_hashes,
                )
                .map_err(err_wrap)?
            } else {
                let (mono_bd, mono_bd_ms) =
                    GpuBorrowChecker::compute_brace_depth(&self.ctx, &mono.tokens).map_err(err_wrap)?;
                bck_gpu_ms += mono_bd_ms;
                GpuBorrowChecker::check_tokens_with_copy_types_on_ctx(
                    &self.ctx,
                    effective_src,
                    &mono.tokens,
                    &mono_bd,
                    &copy_type_hashes,
                )
                .map_err(err_wrap)?
            };
            bck_gpu_ms += bck.gpu_ms;
            if !bck.errors.is_empty() {
                return Err(bck.errors);
            }
        }

        let mangled_opt = if mono.mangled_names.is_empty() { None } else { Some(&mono.mangled_names) };
        let mut fe_out = GpuFrontend::compile_tokens_full_on_ctx(
            &self.ctx,
            effective_src,
            &mono.tokens,
            &mono.tok_hi32,
            mangled_opt,
        )?;

        fe_out.timings.lex_gpu_ms = lex_out.gpu_ms;
        fe_out.timings.lex_wall_ms = lex_wall_ms;
        fe_out.timings.index_gpu_ms += bd_ms + mono.gpu_ms + bck_gpu_ms;
        fe_out.timings.total_gpu_ms += lex_out.gpu_ms + bd_ms + mono.gpu_ms + bck_gpu_ms;
        let mut prog = fe_out.into_compiled_program();
        if opts.run_opt {
            let (opt_prog, opt_ms) = opt::optimize_on_ctx(&self.ctx, &prog).map_err(|msg| {
                vec![CompileError { fn_name: "<opt>".to_string(), code: 96, message: msg, line: 1, col: 1 }]
            })?;
            prog = opt_prog;
            prog.timings.pack_gpu_ms += opt_ms;
            prog.timings.total_gpu_ms += opt_ms;
        }
        prog.timings.total_wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
        Ok(prog)
    }

    /// Compile a multi-file Rust crate starting at `entry_path` (recursively loading `mod foo;` files).
    pub fn compile_crate(&self, entry_path: &Path, opts: CompileOptions) -> Result<CompiledProgram, Vec<CompileError>> {
        let pre = modules::preprocess_crate(entry_path).map_err(|msg| {
            vec![CompileError {
                fn_name: entry_path.display().to_string(),
                code: ERR_MACRO_ERROR,
                message: msg,
                line: 1,
                col: 1,
            }]
        })?;
        // Already preprocessed by `preprocess_crate`.
        self.compile_rust_with_opts(
            pre.source.as_bytes(),
            CompileOptions { run_preprocess: false, run_borrowck: opts.run_borrowck, run_opt: opts.run_opt },
        )
    }

    /// Full Milestone 3 Pipeline all the way to runnable Native Apple Silicon ARM64 machine code on GPU.
    pub fn compile_native_arm64(&self, src: &[u8]) -> Result<(CompiledProgram, Arm64Binary), Vec<CompileError>> {
        self.compile_native_arm64_with_opts(src, CompileOptions::default())
    }

    pub fn compile_native_arm64_with_opts(
        &self,
        src: &[u8],
        opts: CompileOptions,
    ) -> Result<(CompiledProgram, Arm64Binary), Vec<CompileError>> {
        let prog = self.compile_rust_with_opts(src, opts)?;
        let arm64 = Arm64Backend::compile_on_ctx(&self.ctx, &prog).map_err(|msg| {
            vec![CompileError { fn_name: "<arm64>".to_string(), code: 98, message: msg, line: 1, col: 1 }]
        })?;
        Ok((prog, arm64))
    }

    /// Compile a multi-file Rust crate all the way to Native Apple Silicon ARM64 machine code on GPU.
    pub fn compile_crate_arm64(
        &self,
        entry_path: &Path,
        opts: CompileOptions,
    ) -> Result<(CompiledProgram, Arm64Binary), Vec<CompileError>> {
        let prog = self.compile_crate(entry_path, opts)?;
        let arm64 = Arm64Backend::compile_on_ctx(&self.ctx, &prog).map_err(|msg| {
            vec![CompileError { fn_name: "<arm64>".to_string(), code: 98, message: msg, line: 1, col: 1 }]
        })?;
        Ok((prog, arm64))
    }

    /// Compile a single-file or multi-file Rust crate straight into a standalone, zero-linker,
    /// ad-hoc SHA-256 signed macOS ARM64 Mach-O executable on disk (`-o out_path`).
    pub fn build_macho_from_file(
        &self,
        entry_path: &Path,
        out_path: &Path,
        entry_fn: &str,
        opts: CompileOptions,
    ) -> Result<(CompiledProgram, MachoStats), Vec<CompileError>> {
        let (prog, arm64) = self.compile_crate_arm64(entry_path, opts)?;
        let stats = macho::emit_macho_executable(&arm64, entry_fn, out_path).map_err(|msg| {
            vec![CompileError { fn_name: "<macho>".to_string(), code: 97, message: msg, line: 1, col: 1 }]
        })?;
        Ok((prog, stats))
    }

    /// Benchmark Track 1/3B Extensible Frontend directly (256B SWAR/LUT Lexer -> GPU Frontend).
    pub fn compile_frontend_only(&self, src: &[u8]) -> Result<FrontendOutput, Vec<CompileError>> {
        GpuFrontend::compile_full_on_ctx(&self.ctx, src)
    }

    /// Ultra-fast scalar path (256B SWAR/LUT Lexer -> `compiler.metal`) + Native ARM64 GPU emission.
    pub fn compile_scalar_arm64(&self, src: &[u8]) -> Result<(CompiledProgram, Arm64Binary), Vec<CompileError>> {
        let prog = self.compile(src)?;
        let arm64 = Arm64Backend::compile_on_ctx(&self.ctx, &prog).map_err(|msg| {
            vec![CompileError { fn_name: "<arm64>".to_string(), code: 98, message: msg, line: 1, col: 1 }]
        })?;
        Ok((prog, arm64))
    }

    /// Cold-start compile raw Rust source bytes via the fast scalar GPU pipeline (256B SWAR/LUT lexer).
    pub fn compile(&self, src: &[u8]) -> Result<CompiledProgram, Vec<CompileError>> {
        self.compile_with_options(src, true)
    }

    /// Benchmark-mode cold-start compile (skips CPU String function-name extraction).
    pub fn compile_fast_bench(&self, src: &[u8]) -> Result<CompiledProgram, Vec<CompileError>> {
        self.compile_with_options(src, false)
    }

    fn compile_with_options(&self, src: &[u8], extract_names: bool) -> Result<CompiledProgram, Vec<CompileError>> {
        let total_t0 = Instant::now();
        let src_len = src.len();
        if src_len == 0 {
            return Ok(empty_program(0, 0.0, 0.0, total_t0));
        }

        let err_wrap =
            |msg: String| vec![CompileError { fn_name: "<gpu>".to_string(), code: 99, message: msg, line: 1, col: 1 }];

        // --- Stage 0: Upload source bytes to 16B-aligned zero-padded unified-memory GPU buffer ---
        let up_t0 = Instant::now();
        let padded_len = src_len.next_multiple_of(16);
        let mut src_buf = self.ctx.alloc_buffer::<u8>(padded_len).map_err(err_wrap)?;
        {
            let dst = src_buf.as_mut_slice();
            dst[..src_len].copy_from_slice(src);
            dst[src_len..padded_len].fill(0);
        }
        let upload_ms = up_t0.elapsed().as_secs_f64() * 1000.0;

        let src_len_u32 = src_len as u32;
        let num_chunks = src_len.div_ceil(LEX_CHUNK_SIZE);
        let num_chunks_u32 = num_chunks as u32;

        // --- Stage 1: Upgraded 256B SWAR/LUT Parallel 16-State DFA Lexer (Passes 1A..1D in one batch!) ---
        let lex_t0 = Instant::now();
        let chunk_dfas = self.ctx.alloc_buffer::<u64>(num_chunks).map_err(err_wrap)?;
        let scanned_dfas = self.ctx.alloc_buffer::<u64>(num_chunks).map_err(err_wrap)?;
        let chunk_counts = self.ctx.alloc_buffer::<u32>(num_chunks).map_err(err_wrap)?;
        let chunk_offsets = self.ctx.alloc_buffer::<u32>(num_chunks).map_err(err_wrap)?;

        let batch1 = self.ctx.begin_batch().map_err(err_wrap)?;

        batch1.bind_pipeline(self.ctx.pipeline("lex_chunk_dfa"));
        batch1.set_buffer(0, &src_buf);
        batch1.set_buffer(1, &chunk_dfas);
        batch1.set_bytes(2, &src_len_u32);
        batch1.set_bytes(3, &num_chunks_u32);
        batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        let _dfa_scratch =
            encode_scan_dfa(&self.ctx, &batch1, &chunk_dfas, &scanned_dfas, num_chunks).map_err(err_wrap)?;

        batch1.bind_pipeline(self.ctx.pipeline("lex_chunk_count"));
        batch1.set_buffer(0, &src_buf);
        batch1.set_buffer(1, &scanned_dfas);
        batch1.set_buffer(2, &chunk_counts);
        batch1.set_bytes(3, &src_len_u32);
        batch1.set_bytes(4, &num_chunks_u32);
        batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        let tok_count_scratch =
            encode_scan_u32(&self.ctx, &batch1, &chunk_counts, &chunk_offsets, num_chunks).map_err(err_wrap)?;

        let lex_gpu_1 = batch1.commit_and_wait().map_err(err_wrap)?;
        let num_tokens = scan_u32_total(&tok_count_scratch) as usize;

        if num_tokens == 0 {
            let lex_wall_ms = lex_t0.elapsed().as_secs_f64() * 1000.0;
            let mut p = empty_program(src_len, lex_gpu_1, lex_wall_ms, total_t0);
            p.timings.upload_ms = upload_ms;
            return Ok(p);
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

        batch2.bind_pipeline(self.ctx.pipeline("lex_chunk_emit"));
        batch2.set_buffer(0, &src_buf);
        batch2.set_buffer(1, &scanned_dfas);
        batch2.set_buffer(2, &chunk_offsets);
        batch2.set_buffer(3, &tokens_buf);
        batch2.set_buffer(4, &tok_hi32_buf);
        batch2.set_bytes(5, &src_len_u32);
        batch2.set_bytes(6, &num_chunks_u32);
        batch2.dispatch_threads(num_chunks, SCAN_TG_SIZE);

        batch2.bind_pipeline(self.ctx.pipeline("brace_depth_deltas"));
        batch2.set_buffer(0, &tokens_buf);
        batch2.set_buffer(1, &brace_deltas);
        batch2.set_bytes(2, &num_tokens_u32);
        batch2.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let _brace_scratch =
            encode_scan_u32(&self.ctx, &batch2, &brace_deltas, &brace_depth, num_tokens).map_err(err_wrap)?;

        batch2.bind_pipeline(self.ctx.pipeline("mark_top_level_fns"));
        batch2.set_buffer(0, &tokens_buf);
        batch2.set_buffer(1, &brace_depth);
        batch2.set_buffer(2, &fn_flags);
        batch2.set_bytes(3, &num_tokens_u32);
        batch2.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let fn_count_scratch =
            encode_scan_u32(&self.ctx, &batch2, &fn_flags, &fn_indices, num_tokens).map_err(err_wrap)?;

        let batch2_gpu_ms = batch2.commit_and_wait().map_err(err_wrap)?;
        let num_fns = scan_u32_total(&fn_count_scratch) as usize;
        let lex_wall_ms = lex_t0.elapsed().as_secs_f64() * 1000.0;

        if num_fns == 0 {
            let mut p = empty_program(src_len, lex_gpu_1 + batch2_gpu_ms, lex_wall_ms, total_t0);
            p.timings.upload_ms = upload_ms;
            p.timings.num_tokens = num_tokens;
            return Ok(p);
        }

        // --- Stage 2C + 2D: Scatter fn starts, extract headers, GPU symbol table & scan scratch caps ---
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
            encode_scan_u32(&self.ctx, &batch3, &scratch_caps, &scratch_offsets, num_fns).map_err(err_wrap)?;

        let index_gpu_ms = batch3.commit_and_wait().map_err(err_wrap)?;
        let total_scratch_words = scan_u32_total(&scratch_cap_scan) as usize;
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

        let code_len_scan =
            encode_scan_u32(&self.ctx, &batch4, &code_lens, &fn_code_offsets, num_fns).map_err(err_wrap)?;

        let codegen_gpu_ms = batch4.commit_and_wait().map_err(err_wrap)?;
        let total_insns = scan_u32_total(&code_len_scan) as usize;
        let codegen_wall_ms = cg_t0.elapsed().as_secs_f64() * 1000.0;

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
            rodata: Vec::new(),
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

    /// Expose GPU lexing (64B SWAR) alone for differential testing.
    pub fn lex_only(&self, src: &[u8]) -> Result<(Vec<Token>, Vec<u32>), String> {
        let out = lexer_fast::lex_fast(&self.ctx, src)?;
        Ok((out.tokens.as_slice().to_vec(), out.tok_hi32.as_slice().to_vec()))
    }
}

fn empty_program(src_bytes: usize, lex_gpu_ms: f64, lex_wall_ms: f64, total_t0: Instant) -> CompiledProgram {
    CompiledProgram {
        code: Vec::new(),
        rodata: Vec::new(),
        functions: Vec::new(),
        fn_by_name: HashMap::new(),
        timings: CompileTimings {
            upload_ms: 0.0,
            lex_gpu_ms,
            lex_wall_ms,
            index_gpu_ms: 0.0,
            index_wall_ms: 0.0,
            codegen_gpu_ms: 0.0,
            codegen_wall_ms: 0.0,
            pack_gpu_ms: 0.0,
            pack_wall_ms: 0.0,
            total_gpu_ms: lex_gpu_ms,
            total_wall_ms: total_t0.elapsed().as_secs_f64() * 1000.0,
            src_bytes,
            num_tokens: 0,
            num_fns: 0,
            total_insns: 0,
        },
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
