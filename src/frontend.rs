//! Extensible GPU frontend: structs, enums, match, arrays, references, methods, and Union-Find typing (Track 1).
//!
//! Executes a multi-stage Apple Metal compute pipeline over flat GPU SoA tables:
//!   - Stage A: Parallel item discovery (`struct`, `enum`, `const`, `impl`, `fn` & methods),
//!              lock-free symbol table registration, constant evaluation, and inline aggregate layout.
//!   - Stage B: Per-function parallel compilation with Union-Find local type inference,
//!              bounds-checked arrays, `sret` aggregate returns, `match` destructuring,
//!              `for a..b` / `a..=b`, references & auto-deref.
//!   - Stage C: 1-thread-per-instruction dense bytecode packing and `OP_CALL` relocation.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::bytecode::{
    ERR_IMMUTABLE_ASSIGN, ERR_NON_EXHAUSTIVE, ERR_NONE, ERR_TYPE_MISMATCH, ERR_UNKNOWN_FIELD, ERR_UNKNOWN_TRAIT,
    ERR_UNKNOWN_TYPE, ERR_UNKNOWN_VARIANT, FnCompileResult, SCAN_TG_SIZE, TOK_AMP, TOK_APOSTROPHE, TOK_BANG, TOK_CARET,
    TOK_CHAR, TOK_COLON, TOK_COMMA, TOK_EQ, TOK_FLOAT, TOK_IDENT, TOK_INT, TOK_INT_I32, TOK_INT_U8, TOK_INT_U32,
    TOK_INT_U64, TOK_KW_CONST, TOK_KW_FALSE, TOK_KW_FN, TOK_KW_TRUE, TOK_LBRACE, TOK_LBRACKET, TOK_LPAREN, TOK_MINUS,
    TOK_PERCENT, TOK_PIPE, TOK_PLUS, TOK_RBRACE, TOK_RBRACKET, TOK_RPAREN, TOK_SEMI, TOK_SHL, TOK_SHR, TOK_SLASH,
    TOK_STAR, TOK_STRING, TOK_TILDE, Token, error_name,
};
use crate::compiler::{CompileError, CompiledFn, CompiledProgram};
use crate::ir::{
    ConstDef, EnumDef, FE_MAX_ENUM_VARIANTS, FE_MAX_FN_PARAMS, FE_MAX_STRUCT_FIELDS, FN_FLAG_HAS_SRET, FeFnHeader,
    FeParams, FieldDef, FrontendOutput, FrontendTimings, ImplHeader, MethodInfo, StructDef, TraitDef, TypeDesc,
    VariantDef,
};
use crate::lexer_fast::{self, LEGACY_LEX_KERNELS};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, encode_scan_u32, scan_u32_total};
use crate::{SHADER_COMMON, SHADER_LEXER, SHADER_SCAN, vm};

pub const SHADER_FRONTEND: &str = include_str!("shaders/frontend.metal");

pub const FRONTEND_KERNELS: &[&str] = &[
    "fe_brace_depth_deltas",
    "fe_mark_items",
    "fe_scatter_u32",
    "fe_register_structs",
    "fe_register_enums",
    "fe_register_traits",
    "fe_extract_consts",
    "fe_extract_structs",
    "fe_extract_enums",
    "fe_extract_impls",
    "fe_finalize_layouts",
    "fe_extract_fns",
    "fe_compile_functions",
    "fe_extract_code_lens",
    "fe_pack_and_relocate",
];

pub struct GpuFrontend {
    ctx: MetalContext,
}

impl GpuFrontend {
    /// Build a self-contained `GpuFrontend` with all scan, 256B SWAR/LUT lexer, and frontend Metal pipelines.
    pub fn new() -> Result<Self, String> {
        let mut all_kernels: Vec<&str> =
            Vec::with_capacity(SCAN_KERNELS.len() + LEGACY_LEX_KERNELS.len() + FRONTEND_KERNELS.len());
        all_kernels.extend_from_slice(SCAN_KERNELS);
        all_kernels.extend_from_slice(LEGACY_LEX_KERNELS);
        all_kernels.extend_from_slice(FRONTEND_KERNELS);

        let ctx = MetalContext::new(
            &[
                ("common.metal", SHADER_COMMON),
                ("scan.metal", SHADER_SCAN),
                ("lexer.metal", SHADER_LEXER),
                ("frontend.metal", SHADER_FRONTEND),
            ],
            &all_kernels,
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

    /// Cold-start compile raw UTF-8 Rust source bytes on the Metal GPU into a `CompiledProgram`
    /// directly runnable by both `vm::execute` and the ARM64 native backend.
    pub fn compile(&self, src: &[u8]) -> Result<CompiledProgram, Vec<CompileError>> {
        self.compile_full(src).map(FrontendOutput::into_compiled_program)
    }

    /// Cold-start compile raw UTF-8 Rust source bytes returning full `FrontendOutput` metadata.
    pub fn compile_full(&self, src: &[u8]) -> Result<FrontendOutput, Vec<CompileError>> {
        Self::compile_full_on_ctx(&self.ctx, src)
    }

    /// Cold-start compile raw UTF-8 Rust source bytes on any shared `MetalContext` containing
    /// `SCAN_KERNELS`, `FAST_LEX_KERNELS`, and `FRONTEND_KERNELS`.
    pub fn compile_full_on_ctx(ctx: &MetalContext, src: &[u8]) -> Result<FrontendOutput, Vec<CompileError>> {
        let total_t0 = Instant::now();
        let src_len = src.len();
        if src_len == 0 {
            return Ok(empty_output(0));
        }

        let err_wrap = |msg: String| {
            vec![CompileError { fn_name: "<gpu-frontend>".to_string(), code: 99, message: msg, line: 1, col: 1 }]
        };

        let lex_t0 = Instant::now();
        let lex_out = lexer_fast::lex_legacy(ctx, src).map_err(err_wrap)?;
        let lex_wall_ms = lex_t0.elapsed().as_secs_f64() * 1000.0;

        if lex_out.num_tokens == 0 {
            let mut out = empty_output(src_len);
            out.timings.lex_gpu_ms = lex_out.gpu_ms;
            out.timings.lex_wall_ms = lex_wall_ms;
            out.timings.total_gpu_ms = lex_out.gpu_ms;
            out.timings.total_wall_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
            return Ok(out);
        }

        let mut out = Self::compile_tokens_full_on_ctx(ctx, src, &lex_out.tokens, &lex_out.tok_hi32, None)?;
        out.timings.lex_gpu_ms = lex_out.gpu_ms;
        out.timings.lex_wall_ms = lex_wall_ms;
        out.timings.total_gpu_ms += lex_out.gpu_ms;
        out.timings.total_wall_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
        Ok(out)
    }

    /// Compile an already-tokenized GPU buffer pair `(tokens, tok_hi32)` into a `CompiledProgram`.
    /// Designed to accept tokens from either the GPU lexer or Track 2's monomorphization pass.
    pub fn compile_tokens(
        &self,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
    ) -> Result<CompiledProgram, Vec<CompileError>> {
        self.compile_tokens_full(src, tokens, tok_hi32).map(FrontendOutput::into_compiled_program)
    }

    /// Compile an already-tokenized GPU buffer pair returning full `FrontendOutput` metadata.
    pub fn compile_tokens_full(
        &self,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
    ) -> Result<FrontendOutput, Vec<CompileError>> {
        Self::compile_tokens_full_on_ctx(&self.ctx, src, tokens, tok_hi32, None)
    }

    /// Compile an already-tokenized GPU buffer pair on any shared `MetalContext` containing
    /// `SCAN_KERNELS` and `FRONTEND_KERNELS`, optionally naming monomorphized definitions from
    /// `mangled_names`.
    pub fn compile_tokens_full_on_ctx(
        ctx: &MetalContext,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
        mangled_names: Option<&HashMap<u32, String>>,
    ) -> Result<FrontendOutput, Vec<CompileError>> {
        let total_t0 = Instant::now();
        let num_tokens = tokens.len();
        if num_tokens == 0 {
            return Ok(empty_output(src.len()));
        }

        let err_wrap = |msg: String| {
            vec![CompileError { fn_name: "<gpu-frontend>".to_string(), code: 99, message: msg, line: 1, col: 1 }]
        };

        let num_tokens_u32 = num_tokens as u32;

        // --- Stage A0: Brace depth prefix sum + Parallel item discovery (all 6 item kinds in ONE batch!) ---
        let idx_t0 = Instant::now();
        let brace_deltas = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let brace_depth = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;

        let struct_flags = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let enum_flags = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let const_flags = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let impl_flags = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let fn_flags = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let trait_flags = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;

        let struct_indices = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let enum_indices = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let const_indices = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let impl_indices = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let fn_indices = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;
        let trait_indices = ctx.alloc_buffer::<u32>(num_tokens).map_err(err_wrap)?;

        let batch_idx = ctx.begin_batch().map_err(err_wrap)?;

        batch_idx.bind_pipeline(ctx.pipeline("fe_brace_depth_deltas"));
        batch_idx.set_buffer(0, tokens);
        batch_idx.set_buffer(1, &brace_deltas);
        batch_idx.set_bytes(2, &num_tokens_u32);
        batch_idx.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let _brace_scratch =
            encode_scan_u32(ctx, &batch_idx, &brace_deltas, &brace_depth, num_tokens).map_err(err_wrap)?;

        batch_idx.bind_pipeline(ctx.pipeline("fe_mark_items"));
        batch_idx.set_buffer(0, tokens);
        batch_idx.set_buffer(1, &brace_depth);
        batch_idx.set_buffer(2, &struct_flags);
        batch_idx.set_buffer(3, &enum_flags);
        batch_idx.set_buffer(4, &const_flags);
        batch_idx.set_buffer(5, &impl_flags);
        batch_idx.set_buffer(6, &fn_flags);
        batch_idx.set_buffer(7, &trait_flags);
        batch_idx.set_bytes(8, &num_tokens_u32);
        batch_idx.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let struct_scan =
            encode_scan_u32(ctx, &batch_idx, &struct_flags, &struct_indices, num_tokens).map_err(err_wrap)?;
        let enum_scan = encode_scan_u32(ctx, &batch_idx, &enum_flags, &enum_indices, num_tokens).map_err(err_wrap)?;
        let const_scan =
            encode_scan_u32(ctx, &batch_idx, &const_flags, &const_indices, num_tokens).map_err(err_wrap)?;
        let impl_scan = encode_scan_u32(ctx, &batch_idx, &impl_flags, &impl_indices, num_tokens).map_err(err_wrap)?;
        let fn_scan = encode_scan_u32(ctx, &batch_idx, &fn_flags, &fn_indices, num_tokens).map_err(err_wrap)?;
        let trait_scan =
            encode_scan_u32(ctx, &batch_idx, &trait_flags, &trait_indices, num_tokens).map_err(err_wrap)?;

        let index_gpu_ms = batch_idx.commit_and_wait().map_err(err_wrap)?;

        let num_structs = scan_u32_total(&struct_scan) as usize;
        let num_enums = scan_u32_total(&enum_scan) as usize;
        let num_consts = scan_u32_total(&const_scan) as usize;
        let num_impls = scan_u32_total(&impl_scan) as usize;
        let num_raw_fns = scan_u32_total(&fn_scan) as usize;
        let num_traits = scan_u32_total(&trait_scan) as usize;

        if num_raw_fns == 0
            && num_impls == 0
            && num_structs == 0
            && num_enums == 0
            && num_consts == 0
            && num_traits == 0
        {
            let mut out = empty_output(src.len());
            out.timings.index_gpu_ms = index_gpu_ms;
            out.timings.index_wall_ms = idx_t0.elapsed().as_secs_f64() * 1000.0;
            out.timings.total_gpu_ms = index_gpu_ms;
            out.timings.total_wall_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
            out.timings.num_tokens = num_tokens;
            return Ok(out);
        }

        // Extract/unescape string literals into `.rodata` ONLY when `TOK_STRING` tokens exist (zero overhead otherwise!).
        let tokens_slice = tokens.as_slice();
        let (rodata, rodata_maps) = extract_string_rodata(src, tokens_slice);
        let has_rodata: u32 = if rodata_maps.is_some() { 1 } else { 0 };
        let (tok_rodata_off, tok_rodata_len) = if let Some((offs, lens)) = rodata_maps {
            (ctx.upload_slice(&offs).map_err(err_wrap)?, ctx.upload_slice(&lens).map_err(err_wrap)?)
        } else {
            (ctx.alloc_zeroed::<u32>(1).map_err(err_wrap)?, ctx.alloc_zeroed::<u32>(1).map_err(err_wrap)?)
        };

        // --- Stage A1..A4: Scatter, Register, Extract Consts/Structs/Enums/Traits/Impls, Finalize Layouts & Extract Fns ---
        // Every buffer is allocated with len >= 1 (never null) for strict AGX safety.
        let struct_sym_cap = (num_structs * 4).next_power_of_two().max(64);
        let enum_sym_cap = (num_enums * 4).next_power_of_two().max(64);
        let variant_sym_cap = (num_enums * FE_MAX_ENUM_VARIANTS * 4).next_power_of_two().max(64);
        let const_sym_cap = (num_consts * 4).next_power_of_two().max(64);
        let trait_sym_cap = (num_traits * 4).next_power_of_two().max(64);
        let raw_fn_sym_cap = (num_raw_fns * 4).next_power_of_two().max(64);

        let mut params = FeParams {
            num_tokens: num_tokens_u32,
            num_structs: num_structs as u32,
            num_enums: num_enums as u32,
            num_consts: num_consts as u32,
            num_impls: num_impls as u32,
            num_fns: num_raw_fns as u32,
            fn_sym_mask: (raw_fn_sym_cap - 1) as u32,
            struct_sym_mask: (struct_sym_cap - 1) as u32,
            enum_sym_mask: (enum_sym_cap - 1) as u32,
            variant_sym_mask: (variant_sym_cap - 1) as u32,
            const_sym_mask: (const_sym_cap - 1) as u32,
            num_traits: num_traits as u32,
            trait_sym_mask: (trait_sym_cap - 1) as u32,
            has_rodata,
            pad0: 0,
            pad1: 0,
        };

        let struct_start_toks = ctx.alloc_buffer::<u32>(num_structs.max(1)).map_err(err_wrap)?;
        let enum_start_toks = ctx.alloc_buffer::<u32>(num_enums.max(1)).map_err(err_wrap)?;
        let const_start_toks = ctx.alloc_buffer::<u32>(num_consts.max(1)).map_err(err_wrap)?;
        let impl_start_toks = ctx.alloc_buffer::<u32>(num_impls.max(1)).map_err(err_wrap)?;
        let trait_start_toks = ctx.alloc_buffer::<u32>(num_traits.max(1)).map_err(err_wrap)?;
        let raw_fn_start_toks = ctx.alloc_buffer::<u32>(num_raw_fns.max(1)).map_err(err_wrap)?;

        let structs_buf = ctx.alloc_zeroed::<StructDef>(num_structs.max(1)).map_err(err_wrap)?;
        let fields_buf = ctx.alloc_zeroed::<FieldDef>((num_structs * FE_MAX_STRUCT_FIELDS).max(1)).map_err(err_wrap)?;
        let struct_sym_hashes = ctx.alloc_zeroed::<u32>(struct_sym_cap).map_err(err_wrap)?;
        let struct_sym_ids = ctx.alloc_zeroed::<u32>(struct_sym_cap).map_err(err_wrap)?;

        let enums_buf = ctx.alloc_zeroed::<EnumDef>(num_enums.max(1)).map_err(err_wrap)?;
        let variants_buf =
            ctx.alloc_zeroed::<VariantDef>((num_enums * FE_MAX_ENUM_VARIANTS).max(1)).map_err(err_wrap)?;
        let enum_sym_hashes = ctx.alloc_zeroed::<u32>(enum_sym_cap).map_err(err_wrap)?;
        let enum_sym_ids = ctx.alloc_zeroed::<u32>(enum_sym_cap).map_err(err_wrap)?;
        let variant_sym_hashes = ctx.alloc_zeroed::<u32>(variant_sym_cap).map_err(err_wrap)?;
        let variant_sym_ids = ctx.alloc_zeroed::<u32>(variant_sym_cap).map_err(err_wrap)?;

        let consts_buf = ctx.alloc_zeroed::<ConstDef>(num_consts.max(1)).map_err(err_wrap)?;
        let const_sym_hashes = ctx.alloc_zeroed::<u32>(const_sym_cap).map_err(err_wrap)?;
        let const_sym_ids = ctx.alloc_zeroed::<u32>(const_sym_cap).map_err(err_wrap)?;

        let traits_buf = ctx.alloc_zeroed::<TraitDef>(num_traits.max(1)).map_err(err_wrap)?;
        let trait_sym_hashes = ctx.alloc_zeroed::<u32>(trait_sym_cap).map_err(err_wrap)?;
        let trait_sym_ids = ctx.alloc_zeroed::<u32>(trait_sym_cap).map_err(err_wrap)?;

        let impls_buf = ctx.alloc_zeroed::<ImplHeader>(num_impls.max(1)).map_err(err_wrap)?;

        // Encode Stage A1..A3 (and A4 in the same batch when `num_traits == 0`!)
        let batch_layout = ctx.begin_batch().map_err(err_wrap)?;
        let pso_scatter = ctx.pipeline("fe_scatter_u32");

        if num_structs > 0 {
            batch_layout.bind_pipeline(pso_scatter);
            batch_layout.set_buffer(0, &struct_flags);
            batch_layout.set_buffer(1, &struct_indices);
            batch_layout.set_buffer(2, &struct_start_toks);
            batch_layout.set_bytes(3, &num_tokens_u32);
            batch_layout.dispatch_threads(num_tokens, SCAN_TG_SIZE);
        }
        if num_enums > 0 {
            batch_layout.bind_pipeline(pso_scatter);
            batch_layout.set_buffer(0, &enum_flags);
            batch_layout.set_buffer(1, &enum_indices);
            batch_layout.set_buffer(2, &enum_start_toks);
            batch_layout.set_bytes(3, &num_tokens_u32);
            batch_layout.dispatch_threads(num_tokens, SCAN_TG_SIZE);
        }
        if num_consts > 0 {
            batch_layout.bind_pipeline(pso_scatter);
            batch_layout.set_buffer(0, &const_flags);
            batch_layout.set_buffer(1, &const_indices);
            batch_layout.set_buffer(2, &const_start_toks);
            batch_layout.set_bytes(3, &num_tokens_u32);
            batch_layout.dispatch_threads(num_tokens, SCAN_TG_SIZE);
        }
        if num_impls > 0 {
            batch_layout.bind_pipeline(pso_scatter);
            batch_layout.set_buffer(0, &impl_flags);
            batch_layout.set_buffer(1, &impl_indices);
            batch_layout.set_buffer(2, &impl_start_toks);
            batch_layout.set_bytes(3, &num_tokens_u32);
            batch_layout.dispatch_threads(num_tokens, SCAN_TG_SIZE);
        }
        if num_traits > 0 {
            batch_layout.bind_pipeline(pso_scatter);
            batch_layout.set_buffer(0, &trait_flags);
            batch_layout.set_buffer(1, &trait_indices);
            batch_layout.set_buffer(2, &trait_start_toks);
            batch_layout.set_bytes(3, &num_tokens_u32);
            batch_layout.dispatch_threads(num_tokens, SCAN_TG_SIZE);
        }
        if num_raw_fns > 0 {
            batch_layout.bind_pipeline(pso_scatter);
            batch_layout.set_buffer(0, &fn_flags);
            batch_layout.set_buffer(1, &fn_indices);
            batch_layout.set_buffer(2, &raw_fn_start_toks);
            batch_layout.set_bytes(3, &num_tokens_u32);
            batch_layout.dispatch_threads(num_tokens, SCAN_TG_SIZE);
        }

        // Pass A1: Register struct, enum & trait names into symbol tables
        if num_structs > 0 {
            batch_layout.bind_pipeline(ctx.pipeline("fe_register_structs"));
            batch_layout.set_buffer(0, tokens);
            batch_layout.set_buffer(1, &brace_depth);
            batch_layout.set_buffer(2, &struct_start_toks);
            batch_layout.set_buffer(3, &structs_buf);
            batch_layout.set_buffer(4, &struct_sym_hashes);
            batch_layout.set_buffer(5, &struct_sym_ids);
            batch_layout.set_bytes(6, &params);
            batch_layout.dispatch_threads(num_structs, SCAN_TG_SIZE);
        }
        if num_enums > 0 {
            batch_layout.bind_pipeline(ctx.pipeline("fe_register_enums"));
            batch_layout.set_buffer(0, tokens);
            batch_layout.set_buffer(1, &brace_depth);
            batch_layout.set_buffer(2, &enum_start_toks);
            batch_layout.set_buffer(3, &enums_buf);
            batch_layout.set_buffer(4, &enum_sym_hashes);
            batch_layout.set_buffer(5, &enum_sym_ids);
            batch_layout.set_bytes(6, &params);
            batch_layout.dispatch_threads(num_enums, SCAN_TG_SIZE);
        }
        if num_traits > 0 {
            batch_layout.bind_pipeline(ctx.pipeline("fe_register_traits"));
            batch_layout.set_buffer(0, tokens);
            batch_layout.set_buffer(1, &brace_depth);
            batch_layout.set_buffer(2, &trait_start_toks);
            batch_layout.set_buffer(3, &traits_buf);
            batch_layout.set_buffer(4, &trait_sym_hashes);
            batch_layout.set_buffer(5, &trait_sym_ids);
            batch_layout.set_bytes(6, &params);
            batch_layout.dispatch_threads(num_traits, SCAN_TG_SIZE);
        }

        // Pass A2: Extract consts first (so `[T; CONST]` works inside structs/enums/fns!), then structs, enums, impls
        if num_consts > 0 {
            batch_layout.bind_pipeline(ctx.pipeline("fe_extract_consts"));
            batch_layout.set_buffer(0, tokens);
            batch_layout.set_buffer(1, tok_hi32);
            batch_layout.set_buffer(2, &const_start_toks);
            batch_layout.set_buffer(3, &consts_buf);
            batch_layout.set_buffer(4, &const_sym_hashes);
            batch_layout.set_buffer(5, &const_sym_ids);
            batch_layout.set_bytes(6, &params);
            batch_layout.dispatch_threads(num_consts, SCAN_TG_SIZE);
        }
        if num_structs > 0 {
            batch_layout.bind_pipeline(ctx.pipeline("fe_extract_structs"));
            batch_layout.set_buffer(0, tokens);
            batch_layout.set_buffer(1, &structs_buf);
            batch_layout.set_buffer(2, &fields_buf);
            batch_layout.set_buffer(3, &struct_sym_hashes);
            batch_layout.set_buffer(4, &struct_sym_ids);
            batch_layout.set_buffer(5, &enum_sym_hashes);
            batch_layout.set_buffer(6, &enum_sym_ids);
            batch_layout.set_buffer(7, &consts_buf);
            batch_layout.set_buffer(8, &const_sym_hashes);
            batch_layout.set_buffer(9, &const_sym_ids);
            batch_layout.set_bytes(10, &params);
            batch_layout.dispatch_threads(num_structs, SCAN_TG_SIZE);
        }
        if num_enums > 0 {
            batch_layout.bind_pipeline(ctx.pipeline("fe_extract_enums"));
            batch_layout.set_buffer(0, tokens);
            batch_layout.set_buffer(1, &enums_buf);
            batch_layout.set_buffer(2, &variants_buf);
            batch_layout.set_buffer(3, &struct_sym_hashes);
            batch_layout.set_buffer(4, &struct_sym_ids);
            batch_layout.set_buffer(5, &enum_sym_hashes);
            batch_layout.set_buffer(6, &enum_sym_ids);
            batch_layout.set_buffer(7, &variant_sym_hashes);
            batch_layout.set_buffer(8, &variant_sym_ids);
            batch_layout.set_buffer(9, &consts_buf);
            batch_layout.set_buffer(10, &const_sym_hashes);
            batch_layout.set_buffer(11, &const_sym_ids);
            batch_layout.set_bytes(12, &params);
            batch_layout.dispatch_threads(num_enums, SCAN_TG_SIZE);
        }
        if num_impls > 0 {
            batch_layout.bind_pipeline(ctx.pipeline("fe_extract_impls"));
            batch_layout.set_buffer(0, tokens);
            batch_layout.set_buffer(1, &brace_depth);
            batch_layout.set_buffer(2, &impl_start_toks);
            batch_layout.set_buffer(3, &impls_buf);
            batch_layout.set_buffer(4, &struct_sym_hashes);
            batch_layout.set_buffer(5, &struct_sym_ids);
            batch_layout.set_buffer(6, &enum_sym_hashes);
            batch_layout.set_buffer(7, &enum_sym_ids);
            batch_layout.set_buffer(8, &trait_sym_hashes);
            batch_layout.set_buffer(9, &trait_sym_ids);
            batch_layout.set_bytes(10, &params);
            batch_layout.dispatch_threads(num_impls, SCAN_TG_SIZE);
        }

        // Pass A3: Resolve nested aggregate layouts (4 iterations handles arbitrary declaration order & deep nesting)
        let layout_threads = num_structs.max(num_enums);
        if layout_threads > 0 {
            let pso_fin = ctx.pipeline("fe_finalize_layouts");
            for _ in 0..4 {
                batch_layout.bind_pipeline(pso_fin);
                batch_layout.set_buffer(0, &structs_buf);
                batch_layout.set_buffer(1, &fields_buf);
                batch_layout.set_buffer(2, &enums_buf);
                batch_layout.set_buffer(3, &variants_buf);
                batch_layout.set_bytes(4, &params);
                batch_layout.dispatch_threads(layout_threads, SCAN_TG_SIZE);
            }
        }

        // Pass A4: Extract functions & methods!
        // Fast path (`num_traits == 0`): runs in the SAME batch_layout command buffer (zero extra roundtrip).
        // Trait path (`num_traits > 0`): filters out trait declarations & synthesizes un-overridden default trait methods.
        let (
            num_fns,
            layout_gpu_ms,
            total_scratch_words,
            fn_headers_buf,
            fn_param_tys_buf,
            _methods_buf,
            scratch_offsets,
            fn_sym_hashes,
            fn_sym_ids,
        ) = if num_traits == 0 {
            let num_fns = num_raw_fns;
            let fn_headers_buf = ctx.alloc_zeroed::<FeFnHeader>(num_fns.max(1)).map_err(err_wrap)?;
            let fn_param_tys_buf =
                ctx.alloc_zeroed::<TypeDesc>((num_fns * FE_MAX_FN_PARAMS).max(1)).map_err(err_wrap)?;
            let methods_buf = ctx.alloc_zeroed::<MethodInfo>(num_fns.max(1)).map_err(err_wrap)?;
            let scratch_caps = ctx.alloc_buffer::<u32>(num_fns.max(1)).map_err(err_wrap)?;
            let scratch_offsets = ctx.alloc_buffer::<u32>(num_fns.max(1)).map_err(err_wrap)?;
            let fn_sym_hashes = ctx.alloc_zeroed::<u32>(raw_fn_sym_cap).map_err(err_wrap)?;
            let fn_sym_ids = ctx.alloc_zeroed::<u32>(raw_fn_sym_cap).map_err(err_wrap)?;
            let dummy_forced = ctx.alloc_zeroed::<u32>(1).map_err(err_wrap)?;

            let scratch_cap_scan = if num_fns > 0 {
                batch_layout.bind_pipeline(ctx.pipeline("fe_extract_fns"));
                batch_layout.set_buffer(0, tokens);
                batch_layout.set_buffer(1, &brace_depth);
                batch_layout.set_buffer(2, &raw_fn_start_toks);
                batch_layout.set_buffer(3, &impls_buf);
                batch_layout.set_buffer(4, &structs_buf);
                batch_layout.set_buffer(5, &enums_buf);
                batch_layout.set_buffer(6, &struct_sym_hashes);
                batch_layout.set_buffer(7, &struct_sym_ids);
                batch_layout.set_buffer(8, &enum_sym_hashes);
                batch_layout.set_buffer(9, &enum_sym_ids);
                batch_layout.set_buffer(10, &consts_buf);
                batch_layout.set_buffer(11, &const_sym_hashes);
                batch_layout.set_buffer(12, &const_sym_ids);
                batch_layout.set_buffer(13, &fn_headers_buf);
                batch_layout.set_buffer(14, &fn_param_tys_buf);
                batch_layout.set_buffer(15, &methods_buf);
                batch_layout.set_buffer(16, &scratch_caps);
                batch_layout.set_buffer(17, &fn_sym_hashes);
                batch_layout.set_buffer(18, &fn_sym_ids);
                batch_layout.set_buffer(19, &dummy_forced);
                batch_layout.set_bytes(20, &params);
                batch_layout.dispatch_threads(num_fns, SCAN_TG_SIZE);

                Some(encode_scan_u32(ctx, &batch_layout, &scratch_caps, &scratch_offsets, num_fns).map_err(err_wrap)?)
            } else {
                None
            };

            let layout_gpu_ms = batch_layout.commit_and_wait().map_err(err_wrap)?;
            let total_scratch_words = scratch_cap_scan.as_ref().map(|s| scan_u32_total(s) as usize).unwrap_or(0);
            (
                num_fns,
                layout_gpu_ms,
                total_scratch_words,
                fn_headers_buf,
                fn_param_tys_buf,
                methods_buf,
                scratch_offsets,
                fn_sym_hashes,
                fn_sym_ids,
            )
        } else {
            let layout1_gpu_ms = batch_layout.commit_and_wait().map_err(err_wrap)?;

            let traits_slice = &traits_buf.as_slice()[..num_traits];
            let impls_slice = &impls_buf.as_slice()[..num_impls];
            let raw_fns_slice = &raw_fn_start_toks.as_slice()[..num_raw_fns];
            let bd_slice = brace_depth.as_slice();

            let (final_fn_starts, final_forced_impls) =
                synthesize_trait_fns(tokens_slice, bd_slice, raw_fns_slice, traits_slice, impls_slice);

            let num_fns = final_fn_starts.len();
            let fn_sym_cap = (num_fns * 4).next_power_of_two().max(64);
            params.num_fns = num_fns as u32;
            params.fn_sym_mask = (fn_sym_cap - 1) as u32;

            let fn_headers_buf = ctx.alloc_zeroed::<FeFnHeader>(num_fns.max(1)).map_err(err_wrap)?;
            let fn_param_tys_buf =
                ctx.alloc_zeroed::<TypeDesc>((num_fns * FE_MAX_FN_PARAMS).max(1)).map_err(err_wrap)?;
            let methods_buf = ctx.alloc_zeroed::<MethodInfo>(num_fns.max(1)).map_err(err_wrap)?;
            let scratch_caps = ctx.alloc_buffer::<u32>(num_fns.max(1)).map_err(err_wrap)?;
            let scratch_offsets = ctx.alloc_buffer::<u32>(num_fns.max(1)).map_err(err_wrap)?;
            let fn_sym_hashes = ctx.alloc_zeroed::<u32>(fn_sym_cap).map_err(err_wrap)?;
            let fn_sym_ids = ctx.alloc_zeroed::<u32>(fn_sym_cap).map_err(err_wrap)?;

            let (layout2_gpu_ms, total_scratch_words) = if num_fns > 0 {
                let fn_starts_gpu = ctx.upload_slice(&final_fn_starts).map_err(err_wrap)?;
                let forced_impls_gpu = ctx.upload_slice(&final_forced_impls).map_err(err_wrap)?;

                let batch_fns = ctx.begin_batch().map_err(err_wrap)?;
                batch_fns.bind_pipeline(ctx.pipeline("fe_extract_fns"));
                batch_fns.set_buffer(0, tokens);
                batch_fns.set_buffer(1, &brace_depth);
                batch_fns.set_buffer(2, &fn_starts_gpu);
                batch_fns.set_buffer(3, &impls_buf);
                batch_fns.set_buffer(4, &structs_buf);
                batch_fns.set_buffer(5, &enums_buf);
                batch_fns.set_buffer(6, &struct_sym_hashes);
                batch_fns.set_buffer(7, &struct_sym_ids);
                batch_fns.set_buffer(8, &enum_sym_hashes);
                batch_fns.set_buffer(9, &enum_sym_ids);
                batch_fns.set_buffer(10, &consts_buf);
                batch_fns.set_buffer(11, &const_sym_hashes);
                batch_fns.set_buffer(12, &const_sym_ids);
                batch_fns.set_buffer(13, &fn_headers_buf);
                batch_fns.set_buffer(14, &fn_param_tys_buf);
                batch_fns.set_buffer(15, &methods_buf);
                batch_fns.set_buffer(16, &scratch_caps);
                batch_fns.set_buffer(17, &fn_sym_hashes);
                batch_fns.set_buffer(18, &fn_sym_ids);
                batch_fns.set_buffer(19, &forced_impls_gpu);
                batch_fns.set_bytes(20, &params);
                batch_fns.dispatch_threads(num_fns, SCAN_TG_SIZE);

                let sc_scan =
                    encode_scan_u32(ctx, &batch_fns, &scratch_caps, &scratch_offsets, num_fns).map_err(err_wrap)?;
                let ms2 = batch_fns.commit_and_wait().map_err(err_wrap)?;
                (ms2, scan_u32_total(&sc_scan) as usize)
            } else {
                (0.0, 0)
            };

            (
                num_fns,
                layout1_gpu_ms + layout2_gpu_ms,
                total_scratch_words,
                fn_headers_buf,
                fn_param_tys_buf,
                methods_buf,
                scratch_offsets,
                fn_sym_hashes,
                fn_sym_ids,
            )
        };

        let index_wall_ms = idx_t0.elapsed().as_secs_f64() * 1000.0;

        // Check Stage A errors on structs, enums, consts, traits, and impls before codegen.
        let structs_slice = structs_buf.as_slice();
        let enums_slice = enums_buf.as_slice();
        let consts_slice = consts_buf.as_slice();
        let traits_slice = traits_buf.as_slice();
        let impls_slice = impls_buf.as_slice();

        let mut errors = Vec::new();
        for s in &structs_slice[..num_structs] {
            if s.error_code != ERR_NONE {
                errors.push(make_error(src, tokens_slice, "struct", s.name_tok, s.name_tok, s.error_code));
            }
        }
        for e in &enums_slice[..num_enums] {
            if e.error_code != ERR_NONE {
                errors.push(make_error(src, tokens_slice, "enum", e.name_tok, e.name_tok, e.error_code));
            }
        }
        for c in &consts_slice[..num_consts] {
            if c.error_code != ERR_NONE {
                errors.push(make_error(src, tokens_slice, "const", c.name_tok, c.name_tok, c.error_code));
            }
        }
        for td in &traits_slice[..num_traits] {
            if td.error_code != ERR_NONE {
                errors.push(make_error(src, tokens_slice, "trait", td.name_tok, td.name_tok, td.error_code));
            }
        }
        for ih in &impls_slice[..num_impls] {
            if ih.error_code != ERR_NONE {
                let err_tok = if ih.error_code == ERR_UNKNOWN_TRAIT { ih.trait_name_tok } else { ih.target_name_tok };
                errors.push(make_error(src, tokens_slice, "impl", err_tok, err_tok, ih.error_code));
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }

        if num_fns == 0 {
            let mut out = empty_output(src.len());
            out.rodata = rodata;
            out.structs = structs_slice[..num_structs].to_vec();
            out.enums = enums_slice[..num_enums].to_vec();
            out.consts = consts_slice[..num_consts].to_vec();
            out.traits = traits_slice[..num_traits].to_vec();
            out.timings.index_gpu_ms = index_gpu_ms;
            out.timings.index_wall_ms = index_wall_ms;
            out.timings.layout_gpu_ms = layout_gpu_ms;
            out.timings.total_gpu_ms = index_gpu_ms + layout_gpu_ms;
            out.timings.total_wall_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
            out.timings.num_tokens = num_tokens;
            out.timings.num_structs = num_structs;
            out.timings.num_enums = num_enums;
            out.timings.num_consts = num_consts;
            out.timings.num_traits = num_traits;
            out.timings.num_impls = num_impls;
            return Ok(out);
        }

        // --- Stage B: Parallel Function Compilation + Union-Find Type Inference & Lowering ---
        let cg_t0 = Instant::now();
        let scratch_code = ctx.alloc_buffer::<u64>(total_scratch_words.max(1)).map_err(err_wrap)?;
        let results_buf = ctx.alloc_buffer::<FnCompileResult>(num_fns).map_err(err_wrap)?;
        let code_lens = ctx.alloc_buffer::<u32>(num_fns).map_err(err_wrap)?;
        let fn_code_offsets = ctx.alloc_buffer::<u32>(num_fns).map_err(err_wrap)?;
        let num_fns_u32 = num_fns as u32;

        let batch_cg = ctx.begin_batch().map_err(err_wrap)?;

        batch_cg.bind_pipeline(ctx.pipeline("fe_compile_functions"));
        batch_cg.set_buffer(0, tokens);
        batch_cg.set_buffer(1, tok_hi32);
        batch_cg.set_buffer(2, &fn_headers_buf);
        batch_cg.set_buffer(3, &fn_param_tys_buf);
        batch_cg.set_buffer(4, &scratch_offsets);
        batch_cg.set_buffer(5, &fn_sym_hashes);
        batch_cg.set_buffer(6, &fn_sym_ids);
        batch_cg.set_buffer(7, &structs_buf);
        batch_cg.set_buffer(8, &fields_buf);
        batch_cg.set_buffer(9, &struct_sym_hashes);
        batch_cg.set_buffer(10, &struct_sym_ids);
        batch_cg.set_buffer(11, &enums_buf);
        batch_cg.set_buffer(12, &variants_buf);
        batch_cg.set_buffer(13, &enum_sym_hashes);
        batch_cg.set_buffer(14, &enum_sym_ids);
        batch_cg.set_buffer(15, &variant_sym_hashes);
        batch_cg.set_buffer(16, &variant_sym_ids);
        batch_cg.set_buffer(17, &consts_buf);
        batch_cg.set_buffer(18, &const_sym_hashes);
        batch_cg.set_buffer(19, &const_sym_ids);
        batch_cg.set_buffer(20, &impls_buf);
        batch_cg.set_buffer(21, &scratch_code);
        batch_cg.set_buffer(22, &results_buf);
        batch_cg.set_buffer(23, &tok_rodata_off);
        batch_cg.set_buffer(24, &tok_rodata_len);
        batch_cg.set_bytes(25, &params);
        batch_cg.dispatch_threads(num_fns, 64);

        batch_cg.bind_pipeline(ctx.pipeline("fe_extract_code_lens"));
        batch_cg.set_buffer(0, &results_buf);
        batch_cg.set_buffer(1, &code_lens);
        batch_cg.set_bytes(2, &num_fns_u32);
        batch_cg.dispatch_threads(num_fns, SCAN_TG_SIZE);

        let code_len_scan = encode_scan_u32(ctx, &batch_cg, &code_lens, &fn_code_offsets, num_fns).map_err(err_wrap)?;

        let codegen_gpu_ms = batch_cg.commit_and_wait().map_err(err_wrap)?;
        let total_insns = scan_u32_total(&code_len_scan) as usize;
        let codegen_wall_ms = cg_t0.elapsed().as_secs_f64() * 1000.0;

        let results_slice = results_buf.as_slice();
        let headers_slice = fn_headers_buf.as_slice();

        for (fid, res) in results_slice.iter().enumerate() {
            if res.error_code != ERR_NONE {
                let hdr = headers_slice[fid];
                let fn_name = format_fn_name(src, tokens_slice, impls_slice, &hdr, mangled_names);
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

        // --- Stage C: Pack & Relocate ALL instructions in parallel (1 thread = 1 instruction!) ---
        let pack_t0 = Instant::now();
        let mut pack_gpu_ms = 0.0;
        let code = if total_insns > 0 {
            let final_code_buf = ctx.alloc_buffer::<u64>(total_insns).map_err(err_wrap)?;
            let total_insns_u32 = total_insns as u32;

            let batch_pack = ctx.begin_batch().map_err(err_wrap)?;
            batch_pack.bind_pipeline(ctx.pipeline("fe_pack_and_relocate"));
            batch_pack.set_buffer(0, &fn_code_offsets);
            batch_pack.set_buffer(1, &scratch_offsets);
            batch_pack.set_buffer(2, &scratch_code);
            batch_pack.set_buffer(3, &final_code_buf);
            batch_pack.set_bytes(4, &num_fns_u32);
            batch_pack.set_bytes(5, &total_insns_u32);
            batch_pack.dispatch_threads(total_insns, SCAN_TG_SIZE);
            pack_gpu_ms = batch_pack.commit_and_wait().map_err(err_wrap)?;
            final_code_buf.as_slice().to_vec()
        } else {
            Vec::new()
        };
        let pack_wall_ms = pack_t0.elapsed().as_secs_f64() * 1000.0;

        let offsets_slice = fn_code_offsets.as_slice();
        let mut functions = Vec::with_capacity(num_fns);
        let mut fn_by_name = HashMap::with_capacity(num_fns);

        for fid in 0..num_fns {
            let hdr = headers_slice[fid];
            let name = format_fn_name(src, tokens_slice, impls_slice, &hdr, mangled_names);
            let abi_params = hdr.param_count + u32::from((hdr.flags & FN_FLAG_HAS_SRET) != 0);
            let cf = CompiledFn {
                name: name.clone(),
                fn_id: fid as u32,
                pc: offsets_slice[fid],
                code_len: results_slice[fid].code_len,
                param_count: abi_params,
                max_regs: results_slice[fid].max_regs.max(abi_params),
            };
            fn_by_name.insert(name, functions.len());
            functions.push(cf);
        }

        let total_gpu_ms = index_gpu_ms + layout_gpu_ms + codegen_gpu_ms + pack_gpu_ms;
        let total_wall_ms = total_t0.elapsed().as_secs_f64() * 1000.0;

        Ok(FrontendOutput {
            code,
            rodata,
            functions,
            fn_by_name,
            structs: structs_slice[..num_structs].to_vec(),
            enums: enums_slice[..num_enums].to_vec(),
            consts: consts_slice[..num_consts].to_vec(),
            traits: traits_slice[..num_traits].to_vec(),
            timings: FrontendTimings {
                upload_ms: 0.0,
                lex_gpu_ms: 0.0,
                lex_wall_ms: 0.0,
                index_gpu_ms,
                index_wall_ms,
                layout_gpu_ms,
                codegen_gpu_ms,
                codegen_wall_ms,
                pack_gpu_ms,
                pack_wall_ms,
                total_gpu_ms,
                total_wall_ms,
                src_bytes: src.len(),
                num_tokens,
                num_structs,
                num_enums,
                num_consts,
                num_traits,
                num_impls,
                num_fns,
                total_insns,
            },
        })
    }
}

/// Extract & unescape all `TOK_STRING` literals and top-level `const`/`static` fixed-size arrays
/// into a flat `.rodata` byte vector plus per-token `(tok_rodata_off, tok_rodata_len)` maps.
/// Returns `(Vec::new(), None)` with zero allocations when neither strings nor array consts exist.
pub fn extract_string_rodata(src: &[u8], tokens: &[Token]) -> (Vec<u8>, Option<(Vec<u32>, Vec<u32>)>) {
    const HASH_STATIC: u32 = 0xd290_c23b;
    let has_str = tokens.iter().any(|t| t.kind == TOK_STRING);
    let has_const_kw = tokens.iter().any(|t| t.kind == TOK_KW_CONST || (t.kind == TOK_IDENT && t.data == HASH_STATIC));
    if !has_str && !has_const_kw {
        return (Vec::new(), None);
    }
    let mut rodata = Vec::new();
    let mut offs = vec![0u32; tokens.len()];
    let mut lens = vec![0u32; tokens.len()];
    let mut any_emitted = false;

    for (i, t) in tokens.iter().enumerate() {
        if t.kind != TOK_STRING {
            continue;
        }
        any_emitted = true;
        let start = (t.offset as usize).min(src.len());
        let end = (start + t.len as usize).min(src.len());
        let raw = &src[start..end];
        let inner = if raw.len() >= 3 && raw[0] == b'b' && raw[1] == b'"' && raw[raw.len() - 1] == b'"' {
            &raw[2..raw.len() - 1]
        } else if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
            &raw[1..raw.len() - 1]
        } else {
            raw
        };
        let str_off = rodata.len() as u32;
        let mut k = 0usize;
        while k < inner.len() {
            if inner[k] == b'\\' && k + 1 < inner.len() {
                match inner[k + 1] {
                    b'n' => {
                        rodata.push(b'\n');
                        k += 2;
                    }
                    b'r' => {
                        rodata.push(b'\r');
                        k += 2;
                    }
                    b't' => {
                        rodata.push(b'\t');
                        k += 2;
                    }
                    b'\\' => {
                        rodata.push(b'\\');
                        k += 2;
                    }
                    b'"' => {
                        rodata.push(b'"');
                        k += 2;
                    }
                    b'\'' => {
                        rodata.push(b'\'');
                        k += 2;
                    }
                    b'0' => {
                        rodata.push(0);
                        k += 2;
                    }
                    b'x' if k + 3 < inner.len() => {
                        let hi = hex_nibble(inner[k + 2]);
                        let lo = hex_nibble(inner[k + 3]);
                        if let (Some(h), Some(l)) = (hi, lo) {
                            rodata.push((h << 4) | l);
                            k += 4;
                        } else {
                            rodata.push(inner[k + 1]);
                            k += 2;
                        }
                    }
                    b'u' if k + 3 < inner.len() && inner[k + 2] == b'{' => {
                        let mut q = k + 3;
                        let mut cp = 0u32;
                        let mut digits = 0u32;
                        while q < inner.len() && digits < 6 {
                            if let Some(d) = hex_nibble(inner[q]) {
                                cp = (cp << 4) | (d as u32);
                                q += 1;
                                digits += 1;
                            } else {
                                break;
                            }
                        }
                        if digits >= 1 && q < inner.len() && inner[q] == b'}' {
                            if let Some(ch) = char::from_u32(cp) {
                                let mut buf = [0u8; 4];
                                rodata.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                            k = q + 1;
                        } else {
                            rodata.push(inner[k + 1]);
                            k += 2;
                        }
                    }
                    other => {
                        rodata.push(other);
                        k += 2;
                    }
                }
            } else {
                rodata.push(inner[k]);
                k += 1;
            }
        }
        let str_len = (rodata.len() as u32) - str_off;
        offs[i] = str_off;
        lens[i] = str_len;
    }

    if has_const_kw && extract_const_arrays_into_rodata(src, tokens, &mut rodata, &mut offs, &mut lens) {
        any_emitted = true;
    }

    if !any_emitted {
        return (Vec::new(), None);
    }
    (rodata, Some((offs, lens)))
}

fn parse_const_atom_from_src(
    src: &[u8],
    tok: &Token,
    scalar_consts: &HashMap<u32, u64>,
    is_float: bool,
) -> Option<u64> {
    let s = (tok.offset as usize).min(src.len());
    let e = (s + tok.len as usize).min(src.len());
    let raw = std::str::from_utf8(&src[s..e]).ok()?;
    match tok.kind {
        TOK_INT | TOK_INT_U64 | TOK_INT_U32 | TOK_INT_U8 | TOK_INT_I32 => {
            let trimmed = raw
                .trim_end_matches("u64")
                .trim_end_matches("i64")
                .trim_end_matches("u32")
                .trim_end_matches("i32")
                .trim_end_matches("u8")
                .trim_end_matches("usize")
                .trim_end_matches("isize");
            let clean: String = trimmed.chars().filter(|&c| c != '_').collect();
            let v = if let Some(h) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
                u64::from_str_radix(h, 16).ok()?
            } else if let Some(b) = clean.strip_prefix("0b").or_else(|| clean.strip_prefix("0B")) {
                u64::from_str_radix(b, 2).ok()?
            } else if let Some(o) = clean.strip_prefix("0o").or_else(|| clean.strip_prefix("0O")) {
                u64::from_str_radix(o, 8).ok()?
            } else {
                clean.parse::<u64>().ok()?
            };
            Some(if is_float { (v as f64).to_bits() } else { v })
        }
        TOK_FLOAT => {
            let clean: String =
                raw.trim_end_matches("f64").trim_end_matches("f32").chars().filter(|&c| c != '_').collect();
            Some(clean.parse::<f64>().ok()?.to_bits())
        }
        TOK_CHAR => Some(tok.data as u64),
        TOK_KW_TRUE => Some(1),
        TOK_KW_FALSE => Some(0),
        TOK_IDENT => scalar_consts.get(&tok.data).copied(),
        _ => None,
    }
}

fn eval_const_slice_expr(src: &[u8], toks: &[Token], scalar_consts: &HashMap<u32, u64>, is_float: bool) -> Option<u64> {
    if toks.is_empty() {
        return None;
    }
    if is_float {
        if toks.len() == 2 && toks[0].kind == TOK_MINUS {
            let v = parse_const_atom_from_src(src, &toks[1], scalar_consts, true)?;
            return Some(v ^ (1u64 << 63));
        }
        if toks.len() == 1 {
            return parse_const_atom_from_src(src, &toks[0], scalar_consts, true);
        }
        return None;
    }
    // Simple shunting-yard integer constant evaluator (matches `fe_eval_const_expr` precedence).
    let mut vals: Vec<i64> = Vec::new();
    let mut ops: Vec<(u32, u8)> = Vec::new();
    let mut expect_val = true;

    let apply = |op: u32, vals: &mut Vec<i64>| -> Option<()> {
        match op {
            1001 => {
                let v = vals.pop()?;
                vals.push(v.wrapping_neg());
            }
            1002 => {
                let v = vals.pop()?;
                vals.push(!v);
            }
            _ => {
                let r = vals.pop()?;
                let l = vals.pop()?;
                let res = match op {
                    TOK_PLUS => l.wrapping_add(r),
                    TOK_MINUS => l.wrapping_sub(r),
                    TOK_STAR => l.wrapping_mul(r),
                    TOK_SLASH => {
                        if r != 0 {
                            l.wrapping_div(r)
                        } else {
                            0
                        }
                    }
                    TOK_PERCENT => {
                        if r != 0 {
                            l.wrapping_rem(r)
                        } else {
                            0
                        }
                    }
                    TOK_SHL => ((l as u64) << ((r as u32) & 63)) as i64,
                    TOK_SHR => l >> ((r as u32) & 63),
                    TOK_AMP => l & r,
                    TOK_CARET => l ^ r,
                    TOK_PIPE => l | r,
                    _ => return None,
                };
                vals.push(res);
            }
        }
        Some(())
    };

    for t in toks {
        if expect_val {
            match t.kind {
                TOK_LPAREN => ops.push((TOK_LPAREN, 0)),
                TOK_MINUS => ops.push((1001, 13)),
                TOK_BANG | TOK_TILDE => ops.push((1002, 13)),
                TOK_PLUS => {}
                _ => {
                    let v = parse_const_atom_from_src(src, t, scalar_consts, false)?;
                    vals.push(v as i64);
                    expect_val = false;
                }
            }
        } else if t.kind == TOK_RPAREN {
            while let Some((op, _)) = ops.pop() {
                if op == TOK_LPAREN {
                    break;
                }
                apply(op, &mut vals)?;
            }
        } else {
            let prec = match t.kind {
                TOK_STAR | TOK_SLASH | TOK_PERCENT => 11,
                TOK_PLUS | TOK_MINUS => 10,
                TOK_SHL | TOK_SHR => 9,
                TOK_AMP => 8,
                TOK_CARET => 7,
                TOK_PIPE => 6,
                _ => return None,
            };
            while let Some(&(_, p)) = ops.last() {
                if p < prec {
                    break;
                }
                let (op, _) = ops.pop().unwrap();
                apply(op, &mut vals)?;
            }
            ops.push((t.kind, prec));
            expect_val = true;
        }
    }
    while let Some((op, _)) = ops.pop() {
        if op == TOK_LPAREN {
            return None;
        }
        apply(op, &mut vals)?;
    }
    if vals.len() == 1 { Some(vals[0] as u64) } else { None }
}

fn extract_const_arrays_into_rodata(
    src: &[u8],
    tokens: &[Token],
    rodata: &mut Vec<u8>,
    offs: &mut [u32],
    lens: &mut [u32],
) -> bool {
    const HASH_STATIC: u32 = 0xd290_c23b;
    const HASH_U8: u32 = 0x0b42_b2f8;
    const HASH_F64: u32 = 0x0043_5aeb;
    const HASH_F32: u32 = 0x8437_5ec4;

    let mut scalar_consts: HashMap<u32, u64> = HashMap::new();
    let mut emitted_any = false;
    let mut brace_depth = 0u32;
    let n = tokens.len();
    let mut i = 0usize;

    while i < n {
        let k = tokens[i].kind;
        if k == TOK_LBRACE {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if k == TOK_RBRACE {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        let is_const_or_static = brace_depth == 0
            && (k == TOK_KW_CONST
                || (k == TOK_IDENT
                    && tokens[i].data == HASH_STATIC
                    && (i == 0 || tokens[i - 1].kind != TOK_APOSTROPHE)));
        if !is_const_or_static || i + 3 >= n || tokens[i + 1].kind != TOK_IDENT || tokens[i + 2].kind != TOK_COLON {
            i += 1;
            continue;
        }

        let name_tok = i + 1;
        let name_hash = tokens[name_tok].data;

        if tokens[i + 3].kind != TOK_LBRACKET {
            // Track scalar top-level consts so array initializers can reference them!
            let mut p = i + 3;
            let mut is_f = false;
            if tokens[p].kind == TOK_IDENT && (tokens[p].data == HASH_F64 || tokens[p].data == HASH_F32) {
                is_f = true;
            }
            while p < n && tokens[p].kind != TOK_EQ && tokens[p].kind != TOK_SEMI {
                p += 1;
            }
            if p < n && tokens[p].kind == TOK_EQ {
                let eq_start = p + 1;
                let mut q = eq_start;
                let mut bd = 0u32;
                while q < n {
                    if matches!(tokens[q].kind, TOK_LBRACKET | TOK_LPAREN) {
                        bd += 1;
                    } else if matches!(tokens[q].kind, TOK_RBRACKET | TOK_RPAREN) {
                        bd = bd.saturating_sub(1);
                    } else if tokens[q].kind == TOK_SEMI && bd == 0 {
                        break;
                    }
                    q += 1;
                }
                if let Some(v) = eval_const_slice_expr(src, &tokens[eq_start..q], &scalar_consts, is_f) {
                    scalar_consts.insert(name_hash, v);
                }
                i = (q + 1).min(n);
                continue;
            }
            i += 1;
            continue;
        }

        // `const|static NAME: [ElemTy; N] = [ ... ];`
        let mut p = i + 4;
        if p + 4 >= n || tokens[p].kind != TOK_IDENT {
            i += 1;
            continue;
        }
        let elem_hash = tokens[p].data;
        let is_u8 = elem_hash == HASH_U8;
        let is_float = elem_hash == HASH_F64 || elem_hash == HASH_F32;
        p += 1;
        if p >= n || tokens[p].kind != TOK_SEMI {
            i += 1;
            continue;
        }
        p += 1;
        let Some(arr_len_u64) = parse_const_atom_from_src(src, &tokens[p], &scalar_consts, false) else {
            i += 1;
            continue;
        };
        let arr_len = arr_len_u64 as usize;
        p += 1;
        if p + 2 >= n
            || tokens[p].kind != TOK_RBRACKET
            || tokens[p + 1].kind != TOK_EQ
            || tokens[p + 2].kind != TOK_LBRACKET
        {
            i += 1;
            continue;
        }
        let body_start = p + 3;
        let mut q = body_start;
        let mut bd = 1u32;
        while q < n && bd > 0 {
            if tokens[q].kind == TOK_LBRACKET {
                bd += 1;
            } else if tokens[q].kind == TOK_RBRACKET {
                bd -= 1;
                if bd == 0 {
                    break;
                }
            }
            q += 1;
        }
        if bd != 0 {
            i += 1;
            continue;
        }
        let body = &tokens[body_start..q];

        // Check for repeat syntax `[val; N]` at depth 0 inside body.
        let mut semi_pos = None;
        let mut pd = 0u32;
        for (bi, bt) in body.iter().enumerate() {
            if matches!(bt.kind, TOK_LPAREN | TOK_LBRACKET) {
                pd += 1;
            } else if matches!(bt.kind, TOK_RPAREN | TOK_RBRACKET) {
                pd = pd.saturating_sub(1);
            } else if bt.kind == TOK_SEMI && pd == 0 {
                semi_pos = Some(bi);
                break;
            }
        }

        let mut values: Vec<u64> = Vec::with_capacity(arr_len);
        if let Some(sp) = semi_pos {
            if let Some(val) = eval_const_slice_expr(src, &body[..sp], &scalar_consts, is_float) {
                values.resize(arr_len, val);
            }
        } else {
            let mut cur_start = 0usize;
            let mut pd2 = 0u32;
            for bi in 0..=body.len() {
                let at_sep = bi == body.len() || (body[bi].kind == TOK_COMMA && pd2 == 0);
                if !at_sep {
                    if matches!(body[bi].kind, TOK_LPAREN | TOK_LBRACKET) {
                        pd2 += 1;
                    } else if matches!(body[bi].kind, TOK_RPAREN | TOK_RBRACKET) {
                        pd2 = pd2.saturating_sub(1);
                    }
                    continue;
                }
                let slice = &body[cur_start..bi];
                if !slice.is_empty() {
                    if let Some(v) = eval_const_slice_expr(src, slice, &scalar_consts, is_float) {
                        values.push(v);
                    }
                }
                cur_start = bi + 1;
            }
        }

        if values.len() == arr_len {
            // 8-byte align every const array in `.rodata`!
            while (rodata.len() & 7) != 0 {
                rodata.push(0);
            }
            let arr_off = rodata.len() as u32;
            if is_u8 {
                for &v in &values {
                    rodata.push(v as u8);
                }
                while (rodata.len() & 7) != 0 {
                    rodata.push(0);
                }
            } else {
                for &v in &values {
                    rodata.extend_from_slice(&v.to_le_bytes());
                }
            }
            offs[name_tok] = arr_off;
            lens[name_tok] = (rodata.len() as u32) - arr_off;
            emitted_any = true;
        }
        i = (q + 1).min(n);
    }
    emitted_any
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Filter out `fn` declarations nested inside `trait { ... }` blocks and synthesize entries for
/// un-overridden default trait methods onto each `impl Trait for Type`.
pub fn synthesize_trait_fns(
    tokens: &[Token],
    brace_depth: &[u32],
    raw_fn_starts: &[u32],
    traits: &[TraitDef],
    impls: &[ImplHeader],
) -> (Vec<u32>, Vec<u32>) {
    let mut final_starts = Vec::with_capacity(raw_fn_starts.len());
    let mut forced_impls = Vec::with_capacity(raw_fn_starts.len());

    // Keep all non-trait-nested functions (free functions + impl methods) with `forced_impl = u32::MAX`.
    for &fn_tok in raw_fn_starts {
        let in_trait = traits.iter().any(|td| td.error_code == ERR_NONE && fn_tok > td.body_tok && fn_tok < td.end_tok);
        if !in_trait {
            final_starts.push(fn_tok);
            forced_impls.push(u32::MAX);
        }
    }

    // Discover default trait methods (depth-1 `fn` inside trait block whose signature ends with `{` before `;`).
    let mut trait_defaults: Vec<Vec<(u32, u32)>> = vec![Vec::new(); traits.len()];
    for (tid, td) in traits.iter().enumerate() {
        if td.error_code != ERR_NONE || td.body_tok >= td.end_tok {
            continue;
        }
        let mut p = td.body_tok as usize + 1;
        let end = (td.end_tok as usize).min(tokens.len());
        while p < end {
            if tokens[p].kind == TOK_KW_FN && brace_depth[p] == 1 {
                let fn_tok = p as u32;
                let name_hash = if p + 1 < end && tokens[p + 1].kind == TOK_IDENT { tokens[p + 1].data } else { 0 };
                // Scan forward at depth 1 to check whether this trait method has a `{` default body or `;`.
                let mut q = p + 1;
                let mut has_body = false;
                while q < end {
                    if brace_depth[q] == 1 && tokens[q].kind == TOK_LBRACE {
                        has_body = true;
                        break;
                    }
                    if brace_depth[q] == 1 && tokens[q].kind == TOK_SEMI {
                        break;
                    }
                    q += 1;
                }
                if has_body && name_hash != 0 {
                    trait_defaults[tid].push((fn_tok, name_hash));
                }
            }
            p += 1;
        }
    }

    // For each valid `impl Trait for Target`, synthesize any un-overridden default trait methods!
    for (iid, ih) in impls.iter().enumerate() {
        if ih.error_code != ERR_NONE || ih.trait_id == u32::MAX {
            continue;
        }
        let tid = ih.trait_id as usize;
        if tid >= trait_defaults.len() || trait_defaults[tid].is_empty() {
            continue;
        }
        let mut defined = HashSet::new();
        let mut p = ih.body_tok as usize + 1;
        let end = (ih.end_tok as usize).min(tokens.len());
        while p < end {
            if tokens[p].kind == TOK_KW_FN && brace_depth[p] == 1 && p + 1 < end && tokens[p + 1].kind == TOK_IDENT {
                defined.insert(tokens[p + 1].data);
            }
            p += 1;
        }
        for &(m_fn_tok, m_hash) in &trait_defaults[tid] {
            if !defined.contains(&m_hash) {
                final_starts.push(m_fn_tok);
                forced_impls.push(iid as u32);
            }
        }
    }

    (final_starts, forced_impls)
}

fn empty_output(src_bytes: usize) -> FrontendOutput {
    FrontendOutput {
        code: Vec::new(),
        rodata: Vec::new(),
        functions: Vec::new(),
        fn_by_name: HashMap::new(),
        structs: Vec::new(),
        enums: Vec::new(),
        consts: Vec::new(),
        traits: Vec::new(),
        timings: FrontendTimings { src_bytes, ..Default::default() },
    }
}

fn slice_str(src: &[u8], offset: u32, len: u32) -> String {
    let start = (offset as usize).min(src.len());
    let end = (start + len as usize).min(src.len());
    String::from_utf8_lossy(&src[start..end]).into_owned()
}

fn format_fn_name(
    src: &[u8],
    tokens: &[Token],
    impls: &[ImplHeader],
    hdr: &FeFnHeader,
    mangled_names: Option<&HashMap<u32, String>>,
) -> String {
    let raw = if (hdr.name_tok as usize) < tokens.len() {
        let nt = tokens[hdr.name_tok as usize];
        if let Some(m) = mangled_names.and_then(|map| map.get(&nt.data)) {
            m.clone()
        } else {
            slice_str(src, nt.offset, nt.len)
        }
    } else {
        format!("fn_{}", hdr.name_hash)
    };
    if hdr.impl_id != u32::MAX && (hdr.impl_id as usize) < impls.len() {
        let ih = impls[hdr.impl_id as usize];
        if (ih.target_name_tok as usize) < tokens.len() {
            let tt = tokens[ih.target_name_tok as usize];
            let target = if let Some(m) = mangled_names.and_then(|map| map.get(&tt.data)) {
                m.clone()
            } else {
                slice_str(src, tt.offset, tt.len)
            };
            return format!("{}::{}", target, raw);
        }
    }
    raw
}

fn make_error(src: &[u8], tokens: &[Token], kind_label: &str, name_tok: u32, err_tok: u32, code: u32) -> CompileError {
    let item_name = if (name_tok as usize) < tokens.len() {
        let nt = tokens[name_tok as usize];
        format!("{} {}", kind_label, slice_str(src, nt.offset, nt.len))
    } else {
        kind_label.to_string()
    };
    let err_offset = if (err_tok as usize) < tokens.len() { tokens[err_tok as usize].offset as usize } else { 0 };
    let (line, col) = byte_offset_to_line_col(src, err_offset);
    CompileError { fn_name: item_name, code, message: error_name(code).to_string(), line, col }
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

fn assert_eq_vm(prog: &CompiledProgram, fn_name: &str, args: &[i64], expected: i64) -> Result<(), String> {
    let got = vm::execute(prog, fn_name, args)?;
    if got != expected {
        return Err(format!(
            "VM mismatch for `{}`({:?}): expected {}, got {}\nDisassembly:\n{}",
            fn_name,
            args,
            expected,
            got,
            vm::disassemble(prog)
        ));
    }
    Ok(())
}

/// Comprehensive Track 1 GPU frontend test suite covering structs, nested field access,
/// `&`/`&mut` references & deref, `impl` methods + `Self::new`, enums with payloads, `match`
/// (enum destructuring + integer + const + wildcard + `let x = match` + `return match`),
/// arrays (`[a,b,c]`, `[0; N]`, indexing, mutation, bounds-check traps), `for i in 0..10` and `0..=10`,
/// `const`, bitwise vs logical NOT, `as` casts, Union-Find type inference, and semantic diagnostics.
pub fn run_frontend_tests(fe: &GpuFrontend) -> Result<(), String> {
    println!("Running Track 1 GpuFrontend test suite on {}...", fe.device_name());

    let src = r#"
        const SCALE: i64 = 10;
        const ARR_LEN: i64 = 4 + 2;
        const NEG_BIAS: i64 = -5;

        pub struct Rect {
            pub tl: Point,
            pub br: Point,
        }

        pub struct Point {
            pub x: i64,
            pub y: i64,
        }

        impl Point {
            pub fn origin() -> Self {
                Self { x: 0, y: 0 }
            }
            pub fn new(x: i64, y: i64) -> Self {
                Self { x, y }
            }
            pub fn dist2(&self) -> i64 {
                self.x * self.x + self.y * self.y
            }
            pub fn scale(&mut self, k: i64) {
                self.x *= k;
                self.y *= k;
            }
            pub fn add(&self, other: &Self) -> Self {
                Self::new(self.x + other.x, self.y + other.y)
            }
        }

        impl Rect {
            pub fn area(&self) -> i64 {
                (self.br.x - self.tl.x) * (self.br.y - self.tl.y)
            }
        }

        pub enum Shape {
            Empty,
            Circle(i64),
            Box(i64, i64),
            At(Point, i64),
        }

        impl Shape {
            pub fn score(&self) -> i64 {
                match self {
                    Shape::Empty => 0,
                    Shape::Circle(r) => r * r * 3,
                    Shape::Box(w, h) => {
                        let a = w * h;
                        a * 2
                    }
                    Shape::At(p, bonus) => p.dist2() + bonus,
                }
            }
        }

        fn test_structs_and_methods() -> i64 {
            let mut p1 = Point::new(3, 4);
            let p2 = Point::new(1, 2);
            let p3 = p1.add(&p2); // (4, 6) -> dist2 = 52
            p1.scale(2);          // (6, 8) -> dist2 = 100
            let mut r = Rect { tl: Point::new(1, 1), br: Point::new(5, 6) };
            r.br.x += 2;          // br = (7, 6) -> area = 30
            let chained = Point::origin().add(&p2).add(&p3).dist2(); // (5, 8) -> 89
            p1.dist2() + p3.dist2() + r.area() + chained // 100 + 52 + 30 + 89 = 271
        }

        fn mutate_by_val(mut p: Point) -> i64 {
            p.x = 999;
            p.x
        }

        fn test_value_copy_isolation() -> i64 {
            let mut a = Point { x: 10, y: 20 };
            let b = a;
            a.x = 777;
            let mv = mutate_by_val(b);
            b.x + a.y + mv // 10 + 20 + 999 = 1029
        }

        fn test_enums_and_match(k: i64) -> i64 {
            let s1 = Shape::Circle(5);                // 75
            let s2 = Shape::Box(4, 7);                // 56
            let s3 = Shape::Empty;                    // 0
            let s4 = Shape::At(Point::new(2, 3), 10); // 23
            let bonus = match k {
                0 => 100,
                1 => 200,
                SCALE => 1000,
                -1 => -50,
                _ => k * 3,
            };
            s1.score() + s2.score() + s3.score() + s4.score() + bonus
        }

        fn test_return_match(x: i64) -> i64 {
            return match x {
                10 => 777,
                other => other + 1,
            };
        }

        fn bump(x: &mut i64, delta: i64) {
            *x += delta;
        }

        fn test_refs_and_deref() -> i64 {
            let mut x: i64 = 10;
            bump(&mut x, 7);       // 17
            let r = &mut x;
            *r = *r * 2;           // 34
            let mut p = Point::new(5, 8);
            bump(&mut p.x, 10);    // 15
            let mut arr = [1, 2, 3];
            bump(&mut arr[1], 40); // 42
            let mut y = if x > 0 { 5 } else { 9 };
            bump(&mut y, 3);       // 8
            x + p.x + arr[1] + y   // 34 + 15 + 42 + 8 = 99
        }

        fn sum_arr(a: &[i64; ARR_LEN]) -> i64 {
            let mut s = 0;
            for i in 0..a.len() {
                s += a[i];
            }
            s
        }

        fn test_arrays_and_for() -> i64 {
            let mut a: [i64; ARR_LEN] = [1; ARR_LEN];
            for i in 0..ARR_LEN {
                a[i] += i * 2;
            }
            // [1, 3, 5, 7, 9, 11] -> sum = 36
            let mut pts = [Point::new(1, 2), Point::new(3, 4)];
            pts[1].y += 6; // (3, 10) -> dist2 = 109
            let mut incl_sum = 0;
            for i in 1..=10 {
                if i == 5 { continue; }
                if i == 9 { break; }
                incl_sum += i;
            }
            // 1+2+3+4+6+7+8 = 31
            let big = [3; 20];
            let mut big_sum = 0;
            for i in 0..20 { big_sum += big[i]; } // 60
            sum_arr(&a) + incl_sum + big_sum + pts[1].dist2() + NEG_BIAS // 36 + 31 + 60 + 109 - 5 = 231
        }

        fn take_i32(v: i32) -> i32 {
            v + 1
        }

        fn test_not_casts_and_uf(x: i64) -> i64 {
            let b: bool = (x == 0);
            let lb: i64 = (!b) as i64;
            let bn: i64 = !0; // -1
            let tn: i64 = ~5; // -6
            let masked: u32 = (0x1_0000_002A as u32); // 42
            let inferred = 41; // Union-Find infers i32 from take_i32(inferred)
            let inc: i32 = take_i32(inferred);
            lb + bn + tn + (masked as i64) + (inc as i64) // lb - 1 - 6 + 42 + 42 = lb + 77
        }

        fn test_oob(i: i64) -> i64 {
            let arr = [10, 20, 30];
            arr[i]
        }

        fn fib(n: i64) -> i64 {
            if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
        }
    "#;

    let prog =
        fe.compile(src.as_bytes()).map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    assert_eq_vm(&prog, "test_structs_and_methods", &[], 271)?;
    assert_eq_vm(&prog, "test_value_copy_isolation", &[], 1029)?;
    println!("  [PASS] Structs (incl. forward-declared nested), impl methods, Self::new, value-copy isolation");

    assert_eq_vm(&prog, "test_enums_and_match", &[0], 75 + 56 + 23 + 100)?;
    assert_eq_vm(&prog, "test_enums_and_match", &[10], 75 + 56 + 23 + 1000)?;
    assert_eq_vm(&prog, "test_enums_and_match", &[-1], 75 + 56 + 23 - 50)?;
    assert_eq_vm(&prog, "test_enums_and_match", &[7], 75 + 56 + 23 + 21)?;
    assert_eq_vm(&prog, "test_return_match", &[10], 777)?;
    assert_eq_vm(&prog, "test_return_match", &[41], 42)?;
    println!(
        "  [PASS] Enums with payloads, impl on enum, match destructuring / const / wildcard / let-match / return-match"
    );

    assert_eq_vm(&prog, "test_refs_and_deref", &[], 99)?;
    println!("  [PASS] References (&mut scalar, &mut struct field, &mut array elem) and deref mutation");

    assert_eq_vm(&prog, "test_arrays_and_for", &[], 231)?;
    assert_eq_vm(&prog, "test_oob", &[2], 30)?;
    match vm::execute(&prog, "test_oob", &[3]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected bounds-check trap for arr[3], got {:?}", other)),
    }
    match vm::execute(&prog, "test_oob", &[-1]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected bounds-check trap for arr[-1], got {:?}", other)),
    }
    println!("  [PASS] Arrays ([a,b,c], [val; N], [Point; 2], .len(), bounds-check traps) and for a..b / a..=b");

    assert_eq_vm(&prog, "test_not_casts_and_uf", &[0], 77)?;
    assert_eq_vm(&prog, "test_not_casts_and_uf", &[9], 78)?;
    assert_eq_vm(&prog, "fib", &[10], 55)?;
    println!("  [PASS] Bitwise vs logical NOT, `as` casts, Union-Find inference, and Milestone 1 recursion");

    // Semantic & type diagnostic checks
    let diag_cases: &[(&str, u32, &str)] = &[
        ("struct P { x: i64 } fn f() -> i64 { let p = P { x: 1 }; p.nope }", ERR_UNKNOWN_FIELD, "unknown field"),
        (
            "struct P { x: i64 } fn f() -> i64 { let x: i64 = P { x: 1 }; x }",
            ERR_TYPE_MISMATCH,
            "struct-to-i64 mismatch",
        ),
        (
            "struct P { x: i64 } fn f(c: i64) -> i64 { let v = if c > 0 { P { x: 1 } } else { 42 }; 0 }",
            ERR_TYPE_MISMATCH,
            "if/else branch type mismatch",
        ),
        ("fn f(a: i64, b: i32) -> i64 { a + b }", ERR_TYPE_MISMATCH, "i64 + i32 mismatch"),
        (
            "struct P { x: i64 } fn f() -> i64 { let p = P { x: 1 }; p.x = 2; p.x }",
            ERR_IMMUTABLE_ASSIGN,
            "immutable field assign",
        ),
        ("fn f() -> i64 { let x = 5; let r = &mut x; *r }", ERR_IMMUTABLE_ASSIGN, "&mut on immutable local"),
        (
            "struct P { x: i64 } impl P { fn bump(&mut self) { self.x += 1; } } fn f() -> i64 { let p = P { x: 1 }; p.bump(); p.x }",
            ERR_IMMUTABLE_ASSIGN,
            "&mut self on immutable struct",
        ),
        (
            "enum E { A, B } fn f(e: E) -> i64 { match e { E::A => 1 } }",
            ERR_NON_EXHAUSTIVE,
            "non-exhaustive enum match",
        ),
        ("enum E { A(i64), B } fn f() -> i64 { let e = E::Nope; 0 }", ERR_UNKNOWN_VARIANT, "unknown enum variant"),
        ("fn f(x: NoSuchType) -> i64 { 0 }", ERR_UNKNOWN_TYPE, "unknown parameter type"),
    ];

    for &(case_src, expected_code, label) in diag_cases {
        match fe.compile(case_src.as_bytes()) {
            Err(errs) if errs.iter().any(|e| e.code == expected_code) => {}
            other => {
                return Err(format!(
                    "Diagnostic test '{}' failed: expected error code {}, got {:?}",
                    label,
                    expected_code,
                    other.err()
                ));
            }
        }
    }
    println!("  [PASS] All {} GPU semantic & type-checker diagnostics verified", diag_cases.len());

    run_track3b_tests(fe)?;

    println!("\nAll GpuFrontend tests (Track 1 + Track 3B) PASSED!");
    Ok(())
}

fn assert_eq_vm_io(
    prog: &CompiledProgram,
    fn_name: &str,
    args: &[i64],
    expected_val: i64,
    expected_stdout: &str,
) -> Result<(), String> {
    let (got_val, got_stdout) = vm::execute_with_io(prog, fn_name, args)?;
    if got_val != expected_val || got_stdout != expected_stdout {
        return Err(format!(
            "VM IO mismatch for `{}`({:?}): expected ({}, {:?}), got ({}, {:?})\nDisassembly:\n{}",
            fn_name,
            args,
            expected_val,
            expected_stdout,
            got_val,
            got_stdout,
            vm::disassemble(prog)
        ));
    }
    Ok(())
}

/// Comprehensive Track 3B GPU frontend test suite covering:
/// - String literals + `.rodata` + `&str` fat pointers + `TOK_CHAR`
/// - All 13 runtime builtin intrinsics (`__eris_print_i64`, `__eris_write_str`, `__eris_alloc`, etc.)
/// - Traits (`trait` decls, `impl Trait for Type`, default trait method bodies, `ERR_UNKNOWN_TRAIT`)
/// - Tuples `(A, B, ...)` (up to 4 elems, `.0..3`, destructuring `let (x, y) = ...`, `sret`)
/// - Slices (`&[T]` / `&mut [T]`, `&arr` coercion, `&arr[a..b]` sub-slicing, bounds & mutability checks)
/// - `if let` / `while let` & `?` try operator on `Option` / `Result`
/// - Closures (expression & block bodies, capturing outer locals, mutable captures, nested calls)
pub fn run_track3b_tests(fe: &GpuFrontend) -> Result<(), String> {
    println!("Running Track 3B GpuFrontend test suite on {}...", fe.device_name());

    let src = r#"
        // --- 1. Strings, &str, rodata, char literals, and Runtime Builtin Intrinsics ---
        fn greet_str() -> &str {
            "Hello,\tEris!\n"
        }

        fn str_byte_sum(s: &str) -> i64 {
            let mut sum: i64 = 0;
            let bytes = s.as_bytes();
            for i in 0..bytes.len() {
                sum += bytes[i] as i64;
            }
            sum
        }

        fn test_strings_and_io() -> i64 {
            let s: &str = greet_str();
            let sub: &str = &s[0..5];
            __eris_write_str(sub.as_ptr(), sub.len());
            __eris_write_nl();
            __eris_write_i64(s.len());
            __eris_write_nl();
            __eris_print_i64(str_byte_sum("ABC"));
            let ch_a: i64 = 'A';
            let ch_nl: i64 = '\n';
            let b0: i64 = s[0] as i64;
            let empty = "";
            let emp_flag: i64 = if empty.is_empty() { 1 } else { 0 };
            let esc = "a\"b\\c\0";
            // 'A'=65, '\n'=10, 'H'=72, emp_flag=1, esc.len()=6, sub.len()=5 -> 159
            ch_a + ch_nl + b0 + emp_flag + esc.len() + sub.len()
        }

        fn test_str_oob(i: i64) -> i64 {
            let s = "abc";
            s[i] as i64
        }

        fn test_heap_intrinsics() -> i64 {
            let p = __eris_alloc(32);
            __eris_store64(p, 0, 111);
            __eris_store64(p, 8, 222);
            __eris_store8(p, 16, 77);
            let p2 = __eris_realloc(p, 32, 64);
            __eris_store64(p2, 24, 333);
            let sum = __eris_load64(p2, 0)
                    + __eris_load64(p2, 8)
                    + (__eris_load8(p2, 16) as i64)
                    + __eris_load64(p2, 24);
            __eris_dealloc(p2);
            sum // 111 + 222 + 77 + 333 = 743
        }

        fn test_builtin_trap() -> i64 {
            __eris_trap(42);
            0
        }

        fn test_builtin_exit(c: i64) -> i64 {
            __eris_write_i64(99);
            __eris_exit(c);
            999
        }

        // --- 2. Traits (declarations, impl Trait for Type, default method bodies) ---
        trait Measurable {
            fn weight(&self) -> i64;
            fn doubled(&self) -> i64 {
                self.weight() * 2
            }
            fn label_bonus(&self, extra: i64) -> i64 {
                self.weight() + extra
            }
        }

        struct BoxItem {
            w: i64,
            h: i64,
        }

        struct Coin {
            val: i64,
        }

        impl Measurable for BoxItem {
            fn weight(&self) -> i64 {
                self.w * self.h
            }
            // Inherits default `doubled(&self)` and `label_bonus(&self, extra)`!
        }

        impl Measurable for Coin {
            fn weight(&self) -> i64 {
                self.val
            }
            // Overrides default `doubled(&self)`!
            fn doubled(&self) -> i64 {
                self.val * 3
            }
        }

        impl Measurable for i64 {
            fn weight(&self) -> i64 {
                *self + 1
            }
        }

        fn test_traits() -> i64 {
            let b = BoxItem { w: 4, h: 5 };
            let c = Coin { val: 10 };
            let n: i64 = 7;
            // b.weight()=20, b.doubled()=40, b.label_bonus(3)=23, BoxItem::weight(&b)=20
            // c.weight()=10, c.doubled()=30 (overridden), c.label_bonus(5)=15
            // n.weight()=8, n.doubled()=16
            b.weight() + b.doubled() + b.label_bonus(3) + BoxItem::weight(&b)
                + c.weight() + c.doubled() + c.label_bonus(5)
                + n.weight() + n.doubled() // 20+40+23+20+10+30+15+8+16 = 182
        }

        // --- 3. Tuples (up to 4 elements, .0..3, destructuring, params, sret return) ---
        fn swap_pair(p: (i64, i64)) -> (i64, i64) {
            (p.1, p.0)
        }

        fn make_quad(a: i64, b: i64) -> (i64, i64, i64, i64) {
            (a, b, a + b, a * b)
        }

        fn test_tuples() -> i64 {
            let mut t = (10, 20);
            t.0 += 5; // (15, 20)
            let sw = swap_pair(t); // (20, 15)
            let (mut x, y) = sw;
            x += 100; // x=120, y=15
            let q = make_quad(3, 4); // (3, 4, 7, 12)
            let (q0, _, q2, q3) = q;
            let mixed = (BoxItem { w: 2, h: 3 }, "hi");
            let b_part = mixed.0;
            let s_part = mixed.1;
            // 120 + 15 + 3 + 7 + 12 + 6 + 2 = 165
            x + y + q0 + q2 + q3 + b_part.weight() + s_part.len()
        }

        // --- 4. Slices (&[T], &mut [T], &arr coercion, &arr[a..b] sub-slicing) ---
        fn sum_slice(s: &[i64]) -> i64 {
            let mut total = 0;
            for i in 0..s.len() {
                total += s[i];
            }
            total
        }

        fn bump_slice(s: &mut [i64], delta: i64) {
            for i in 0..s.len() {
                s[i] += delta;
            }
        }

        fn test_slices_ordered() -> i64 {
            let mut arr = [10, 20, 30, 40, 50];
            let s0 = sum_slice(&arr);         // 150
            let mid = &arr[1..4];             // [20, 30, 40]
            let smid = sum_slice(mid);        // 90
            let shead = sum_slice(&arr[..2]); // 30
            let stail = sum_slice(&arr[3..]); // 90
            let sincl = sum_slice(&arr[1..=2]); // 50
            let ssub = sum_slice(&mid[1..3]); // 70
            bump_slice(&mut arr[1..4], 5);    // [10, 25, 35, 45, 50]
            let ms: &mut [i64] = &mut arr;
            ms[0] = 100;                      // [100, 25, 35, 45, 50] -> 255
            s0 + smid + shead + stail + sincl + ssub + sum_slice(&arr)
            // 150 + 90 + 30 + 90 + 50 + 70 + 255 = 735
        }

        fn test_slice_oob(i: i64) -> i64 {
            let arr = [1, 2, 3, 4];
            let s = &arr[1..3];
            s[i]
        }

        fn test_subslice_oob(lo: i64, hi: i64) -> i64 {
            let arr = [1, 2, 3];
            let s = &arr[lo..hi];
            s.len()
        }

        // --- 5. if let, while let, and ? Try Operator ---
        enum Opt {
            None,
            Some(i64),
        }

        enum Res {
            Ok(i64),
            Err(i64),
        }

        struct Counter {
            cur: i64,
            limit: i64,
        }

        impl Counter {
            fn next(&mut self) -> Opt {
                if self.cur < self.limit {
                    let v = self.cur;
                    self.cur += 1;
                    Opt::Some(v)
                } else {
                    Opt::None
                }
            }
        }

        fn test_if_let_while_let() -> i64 {
            let a = Opt::Some(42);
            let b = Opt::None;
            let mut acc = 0;
            if let Opt::Some(v) = a {
                acc += v; // +42
            } else {
                acc += 1000;
            }
            let r = if let Opt::Some(v) = b {
                v
            } else if let Opt::Some(v) = a {
                v + 8 // 50
            } else {
                0
            };
            acc += r; // 92

            let mut c = Counter { cur: 1, limit: 6 };
            while let Opt::Some(x) = c.next() {
                acc += x; // +1+2+3+4+5 = +15
            }
            acc // 107
        }

        fn checked_div_res(a: i64, b: i64) -> Res {
            if b == 0 { Res::Err(-100) } else { Res::Ok(a / b) }
        }

        fn compute_res(a: i64, b: i64, c: i64) -> Res {
            let x = checked_div_res(a, b)?;
            let y = checked_div_res(x + 10, c)?;
            Res::Ok(y * 2)
        }

        fn checked_half_opt(a: i64) -> Opt {
            if a % 2 == 0 { Opt::Some(a / 2) } else { Opt::None }
        }

        fn compute_opt(a: i64) -> Opt {
            let h1 = checked_half_opt(a)?;
            let h2 = checked_half_opt(h1)?;
            Opt::Some(h2 + 1)
        }

        fn test_try_operator(mode: i64) -> i64 {
            if mode == 0 {
                match compute_res(20, 2, 5) { // 20/2=10, (10+10)/5=4, 4*2=8
                    Res::Ok(v) => v,
                    Res::Err(e) => e,
                }
            } else if mode == 1 {
                match compute_res(20, 0, 5) { // early Err(-100)
                    Res::Ok(v) => v,
                    Res::Err(e) => e,
                }
            } else if mode == 2 {
                match compute_opt(20) { // 20->10->5->6
                    Opt::Some(v) => v,
                    Opt::None => -1,
                }
            } else {
                match compute_opt(14) { // 14->7->None
                    Opt::Some(v) => v,
                    Opt::None => -1,
                }
            }
        }

        // --- 6. Closures (inline expr & block bodies, captures, mutable captures, nested calls) ---
        fn test_closures() -> i64 {
            let double = |x: i64| x * 2;
            let k = 10;
            let add_k = |x: i64| x + k;
            let zero_arg = || k * 3;
            let untyped = |a, b| a * 10 + b;
            let blk = |a: i64, b: i64| {
                let t = a + b;
                if t > 5 {
                    return t * k;
                }
                t + 1
            };
            let mut sum = 0;
            let accum = |v: i64| {
                sum += v;
                sum
            };
            let r1 = double(21);        // 42
            let r2 = add_k(double(5));  // 20 (nested closure call!)
            let r3 = zero_arg();        // 30
            let r4 = untyped(3, 4);     // 34
            let r5 = blk(4, 3);         // 70 (early return inside block closure)
            let r6 = blk(1, 2);         // 4
            accum(11);
            let r7 = accum(22);         // 33 (mutable capture!)
            // 42 + 20 + 30 + 34 + 70 + 4 + 33 + 33 = 266
            r1 + r2 + r3 + r4 + r5 + r6 + r7 + sum
        }
    "#;

    let prog =
        fe.compile(src.as_bytes()).map_err(|errs| errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("\n"))?;

    // 1. Strings, &str, rodata, char literals, IO builtins
    assert_eq_vm_io(&prog, "test_strings_and_io", &[], 159, "Hello\n13\n198\n")?;
    assert_eq_vm(&prog, "test_str_oob", &[1], b'b' as i64)?;
    match vm::execute(&prog, "test_str_oob", &[3]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected bounds trap for s[3], got {:?}", other)),
    }
    assert_eq_vm(&prog, "test_heap_intrinsics", &[], 743)?;
    match vm::execute(&prog, "test_builtin_trap", &[]) {
        Err(msg) if msg.contains("code 42") => {}
        other => return Err(format!("Expected trap code 42, got {:?}", other)),
    }
    assert_eq_vm_io(&prog, "test_builtin_exit", &[7], 7, "99")?;
    println!("  [PASS] Strings, &str, .rodata escapes, char literals, and all 13 builtin intrinsics");

    // 2. Traits
    assert_eq_vm(&prog, "test_traits", &[], 182)?;
    println!("  [PASS] Traits (declarations, impl Trait for Struct/i64, default & overridden methods)");

    // 3. Tuples
    assert_eq_vm(&prog, "test_tuples", &[], 165)?;
    println!("  [PASS] Tuples ((A,B), 4-tuples, .0..3, destructuring, params, sret return)");

    // 4. Slices
    assert_eq_vm(&prog, "test_slices_ordered", &[], 735)?;
    assert_eq_vm(&prog, "test_slice_oob", &[1], 3)?;
    match vm::execute(&prog, "test_slice_oob", &[2]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected slice bounds trap for s[2], got {:?}", other)),
    }
    match vm::execute(&prog, "test_subslice_oob", &[2, 1]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected subslice range trap for [2..1], got {:?}", other)),
    }
    match vm::execute(&prog, "test_subslice_oob", &[0, 5]) {
        Err(msg) if msg.contains("index out of bounds") => {}
        other => return Err(format!("Expected subslice range trap for [0..5], got {:?}", other)),
    }
    println!("  [PASS] Slices (&[T], &mut [T], &arr coercion, &arr[a..b] sub-slicing, bounds traps)");

    // 5. if let, while let, ? try operator
    assert_eq_vm(&prog, "test_if_let_while_let", &[], 107)?;
    assert_eq_vm(&prog, "test_try_operator", &[0], 8)?;
    assert_eq_vm(&prog, "test_try_operator", &[1], -100)?;
    assert_eq_vm(&prog, "test_try_operator", &[2], 6)?;
    assert_eq_vm(&prog, "test_try_operator", &[3], -1)?;
    println!("  [PASS] if let, else if let, while let, and ? try operator on Option & Result");

    // 6. Closures
    assert_eq_vm(&prog, "test_closures", &[], 266)?;
    println!("  [PASS] Closures (expr & block bodies, captures, mutable captures, early return, nested calls)");

    // 7. Track 3B semantic diagnostics
    let diag_cases: &[(&str, u32, &str)] = &[
        ("struct P { x: i64 } impl NoSuchTrait for P { fn f(&self) -> i64 { 0 } }", ERR_UNKNOWN_TRAIT, "unknown trait"),
        ("fn f(s: &[i64]) { s[0] = 5; }", ERR_IMMUTABLE_ASSIGN, "assign through immutable slice"),
        ("fn g(s: &mut [i64]) {} fn f() { let a = [1, 2]; g(&a); }", ERR_IMMUTABLE_ASSIGN, "&arr to &mut [i64]"),
    ];
    for &(case_src, expected_code, label) in diag_cases {
        match fe.compile(case_src.as_bytes()) {
            Err(errs) if errs.iter().any(|e| e.code == expected_code) => {}
            other => {
                return Err(format!(
                    "Track 3B diagnostic '{}' failed: expected error code {}, got {:?}",
                    label,
                    expected_code,
                    other.err()
                ));
            }
        }
    }
    println!("  [PASS] Track 3B semantic diagnostics (ERR_UNKNOWN_TRAIT, slice mutability)");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytecode::{TOK_KW_IMPL, TOK_KW_TRAIT, TOK_RBRACE};
    use crate::ir::TY_STRUCT;
    use crate::lexer_fast;

    #[test]
    fn test_extract_string_rodata_escapes_and_fast_path() {
        // Fast path: zero strings -> empty rodata and no allocations.
        let src_no_str = b"fn main() -> i64 { 42 }";
        let toks_no_str = [Token { kind: TOK_KW_FN, offset: 0, len: 2, data: 0 }];
        let (ro, tbl_no_str) = extract_string_rodata(src_no_str, &toks_no_str);
        assert!(ro.is_empty());
        assert!(tbl_no_str.is_none());

        // Escapes: \n \r \t \\ \" \' \0 \x41
        let src = br#"let s = "hi\n\r\t\\\"\'\0\x41!";"#;
        let start = src.iter().position(|&b| b == b'"').unwrap();
        let end = src.iter().rposition(|&b| b == b'"').unwrap() + 1;
        let toks = [Token { kind: TOK_STRING, offset: start as u32, len: (end - start) as u32, data: 0 }];
        let (ro, tbl) = extract_string_rodata(src, &toks);
        let (off, len) = tbl.expect("string table should be populated");
        assert_eq!(&ro, b"hi\n\r\t\\\"'\0A!");
        assert_eq!(off, vec![0]);
        assert_eq!(len, vec![11]);
    }

    #[test]
    fn test_synthesize_trait_fns_defaults_and_overrides() {
        let src = r#"
            trait T {
                fn req(&self) -> i64;
                fn def(&self) -> i64 { self.req() * 2 }
            }
            struct A { x: i64 }
            struct B { x: i64 }
            impl T for A {
                fn req(&self) -> i64 { self.x }
            }
            impl T for B {
                fn req(&self) -> i64 { self.x }
                fn def(&self) -> i64 { self.x * 3 }
            }
            fn top() -> i64 { 0 }
        "#;
        let raw = lexer_fast::cpu_reference_lex(src.as_bytes());
        let tokens: Vec<Token> =
            raw.iter().map(|&(kind, offset, len, data, _)| Token { kind, offset, len, data }).collect();
        let mut brace_depth = Vec::with_capacity(tokens.len());
        let mut d = 0u32;
        for t in &tokens {
            brace_depth.push(d);
            if t.kind == TOK_LBRACE {
                d += 1;
            } else if t.kind == TOK_RBRACE {
                d = d.saturating_sub(1);
            }
        }
        let raw_fn_starts: Vec<u32> = tokens
            .iter()
            .enumerate()
            .filter(|&(i, t)| t.kind == TOK_KW_FN && brace_depth[i] <= 1)
            .map(|(i, _)| i as u32)
            .collect();
        // Locate trait T and impl A / impl B ranges.
        let trait_tok = tokens.iter().position(|t| t.kind == TOK_KW_TRAIT).unwrap() as u32;
        let trait_body = (trait_tok as usize..tokens.len()).find(|&i| tokens[i].kind == TOK_LBRACE).unwrap() as u32;
        let trait_end = ((trait_body as usize + 1)..tokens.len())
            .find(|&i| tokens[i].kind == TOK_RBRACE && brace_depth[i] == 1)
            .unwrap() as u32
            + 1;
        let traits = [TraitDef {
            name_tok: trait_tok + 1,
            name_hash: tokens[trait_tok as usize + 1].data,
            start_tok: trait_tok,
            body_tok: trait_body,
            end_tok: trait_end,
            error_code: ERR_NONE,
            pad0: 0,
            pad1: 0,
        }];
        let mut impls = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            if t.kind == TOK_KW_IMPL && brace_depth[i] == 0 {
                let body = (i..tokens.len()).find(|&j| tokens[j].kind == TOK_LBRACE).unwrap() as u32;
                let end = ((body as usize + 1)..tokens.len())
                    .find(|&j| tokens[j].kind == TOK_RBRACE && brace_depth[j] == 1)
                    .unwrap() as u32
                    + 1;
                impls.push(ImplHeader {
                    target_name_tok: i as u32 + 3,
                    target_hash: tokens[i + 3].data,
                    target_kind: TY_STRUCT,
                    target_id: impls.len() as u32,
                    start_tok: i as u32,
                    body_tok: body,
                    end_tok: end,
                    error_code: ERR_NONE,
                    trait_id: 0,
                    trait_name_tok: i as u32 + 1,
                    pad0: 0,
                    pad1: 0,
                });
            }
        }
        let (final_starts, forced) = synthesize_trait_fns(&tokens, &brace_depth, &raw_fn_starts, &traits, &impls);
        // Raw fns had 6 (`T::req`, `T::def`, `A::req`, `B::req`, `B::def`, `top`).
        // Filtered out 2 trait decls -> 4; synthesized 1 default `T::def` for impl 0 (`A`), NOT for `B` (overridden) -> 5 total.
        assert_eq!(final_starts.len(), 5);
        assert_eq!(forced, vec![u32::MAX, u32::MAX, u32::MAX, u32::MAX, 0]);
    }

    #[test]
    fn test_frontend_shader_agx_safety_and_buffer_limit() {
        let src = include_str!("shaders/frontend.metal");
        // Verify every kernel declared in FRONTEND_KERNELS exists in frontend.metal.
        for &k in FRONTEND_KERNELS {
            assert!(
                src.contains(&format!("kernel void {}(", k)),
                "Missing expected Metal kernel `{}` in frontend.metal",
                k
            );
        }
        // Verify max [[buffer(N)]] across all kernels is strictly <= 29 (<= 30 buffers; Metal hardware limit is 31).
        let mut max_buf: u32 = 0;
        for part in src.split("[[buffer(").skip(1) {
            if let Some(end) = part.find(")]]") {
                let n: u32 = part[..end].trim().parse().expect("valid buffer index");
                if n > max_buf {
                    max_buf = n;
                }
            }
        }
        assert!(max_buf <= 29, "Metal buffer binding index {} exceeds safe limit (<= 29 -> 30 buffers)", max_buf);

        // Strip single-line comments before checking AGX safety patterns in code.
        let code_only: String = src.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
        assert!(!code_only.contains("nullptr"), "frontend.metal code must never use nullptr");
        assert!(!code_only.contains("switch ("), "frontend.metal code should avoid switch statements for AGX safety");

        // Verify all large multi-call-site helpers carry `__attribute__((noinline))`.
        for helper in [
            "fe_parse_base_type",
            "fe_parse_type",
            "fe_emit_memcpy_qwords",
            "fe_unify_types",
            "fe_finish_builtin",
            "fe_coerce_to_slice",
            "fe_emit_try_op",
            "fe_finish_call",
            "fe_place_call_arg",
            "fe_apply_op",
            "fe_parse_expr",
            "fe_parse_cond_or_let",
            "fe_try_enter_block_closure",
            "fe_match_subpat",
            "fe_emit_pat_binds",
            "fe_emit_seq_eq",
            "fe_emit_aggregate_eq",
            "fe_emit_str_trim",
            "fe_emit_is_ascii",
            "fe_emit_split_at",
            "fe_emit_hash_key",
            "fe_emit_option_copied",
            "fe_emit_mem_swap_or_replace",
            "fe_emit_char_to_str_hdr",
            "fe_emit_int_pow",
            "fe_emit_str_find",
            "fe_emit_str_strip",
            "fe_emit_str_lines_step",
            "fe_emit_str_ws_step",
            "fe_emit_str_chars_step",
            "fe_emit_str_chars_rev_step",
            "fe_emit_str_split_step",
            "fe_emit_seq_sort",
            "fe_emit_seq_is_sorted",
            "fe_emit_binary_search",
            "fe_emit_str_repeat",
            "fe_emit_str_replace",
            "fe_emit_fmt_push",
            "fe_emit_str_parse_int",
            "fe_emit_seq_pred",
            "fe_emit_seq_swap",
            "fe_emit_seq_reverse",
            "fe_emit_seq_fill",
            "fe_emit_bit_intrinsic",
            "fe_emit_sat_arith",
        ] {
            let needle = format!("__attribute__((noinline))\nstatic ");
            let idx = src.find(&format!("{}(", helper)).expect("helper must exist");
            let prefix = &src[idx.saturating_sub(80)..idx];
            assert!(
                prefix.contains(&needle),
                "Large helper `{}` must be marked `__attribute__((noinline)) static` for Apple M5 AGX safety",
                helper
            );
        }
    }

    #[test]
    fn test_extract_const_arrays_into_rodata() {
        let src = br#"
            const BASE: i64 = 5;
            const LUT: [u32; 4] = [0x10, 0x20, 0x30, 0x40];
            static BYTES: [u8; 4] = [b'a', b'b', 67, 0xff];
            const REP: [i64; 3] = [-BASE; 3];
            const FLOATS: [f64; 2] = [1.5, -2.25];
            const EXPR: [i64; 2] = [BASE * 2 + 1, (BASE - 1) << 2];
        "#;
        let raw = lexer_fast::cpu_reference_lex(src);
        let tokens: Vec<Token> =
            raw.into_iter().map(|(kind, offset, len, data, _)| Token { kind, offset, len, data }).collect();
        let (rodata, maps) = extract_string_rodata(src, &tokens);
        let (offs, lens) = maps.expect("const arrays must populate rodata");
        assert!(!rodata.is_empty());

        let find_name = |name: &[u8]| -> usize {
            let h = crate::bytecode::fnv1a_32(name);
            tokens.iter().position(|t| t.kind == TOK_IDENT && t.data == h).expect("ident token")
        };

        // LUT: 4 x 8-byte u64 LE
        let i_lut = find_name(b"LUT");
        assert_eq!(lens[i_lut], 32);
        let o_lut = offs[i_lut] as usize;
        for (idx, expected) in [0x10u64, 0x20, 0x30, 0x40].iter().enumerate() {
            let got = u64::from_le_bytes(rodata[o_lut + idx * 8..o_lut + (idx + 1) * 8].try_into().unwrap());
            assert_eq!(got, *expected);
        }

        // BYTES: 4 x 1-byte u8 (padded to 8-byte alignment in .rodata for safe qword memcpy)
        let i_bytes = find_name(b"BYTES");
        assert_eq!(lens[i_bytes], 8);
        let o_bytes = offs[i_bytes] as usize;
        assert_eq!(&rodata[o_bytes..o_bytes + 4], &[b'a', b'b', 67, 0xff]);

        // REP: [-5; 3]
        let i_rep = find_name(b"REP");
        assert_eq!(lens[i_rep], 24);
        let o_rep = offs[i_rep] as usize;
        for idx in 0..3 {
            let got = i64::from_le_bytes(rodata[o_rep + idx * 8..o_rep + (idx + 1) * 8].try_into().unwrap());
            assert_eq!(got, -5);
        }

        // FLOATS: [1.5, -2.25]
        let i_flt = find_name(b"FLOATS");
        assert_eq!(lens[i_flt], 16);
        let o_flt = offs[i_flt] as usize;
        let f0 = f64::from_bits(u64::from_le_bytes(rodata[o_flt..o_flt + 8].try_into().unwrap()));
        let f1 = f64::from_bits(u64::from_le_bytes(rodata[o_flt + 8..o_flt + 16].try_into().unwrap()));
        assert_eq!(f0, 1.5);
        assert_eq!(f1, -2.25);

        // EXPR: [11, 16]
        let i_expr = find_name(b"EXPR");
        assert_eq!(lens[i_expr], 16);
        let o_expr = offs[i_expr] as usize;
        let e0 = i64::from_le_bytes(rodata[o_expr..o_expr + 8].try_into().unwrap());
        let e1 = i64::from_le_bytes(rodata[o_expr + 8..o_expr + 16].try_into().unwrap());
        assert_eq!(e0, 11);
        assert_eq!(e1, 16);
    }

    #[test]
    fn test_gpu_frontend_full_m2_and_track3b_suite() {
        let fe = match GpuFrontend::new() {
            Ok(fe) => fe,
            Err(e) if e.contains("No Apple Metal GPU device available") => {
                // Skip cleanly only when running inside a sandbox/headless environment without a Metal device.
                return;
            }
            Err(e) => panic!("GpuFrontend::new() Metal initialization/shader compilation failed: {}", e),
        };
        run_frontend_tests(&fe).expect("run_frontend_tests (M2 + Track 3B) should pass");
    }
}
