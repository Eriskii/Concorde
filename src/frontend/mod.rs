//! Extensible GPU frontend: structs, enums, match, arrays, references, methods, and Union-Find typing (Track 1).
//!
//! Executes a multi-stage Apple Metal compute pipeline over flat GPU SoA tables:
//!   - Stage A: Parallel item discovery (`struct`, `enum`, `const`, `impl`, `fn` & methods),
//!              lock-free symbol table registration, constant evaluation, and inline aggregate layout.
//!   - Stage B: Per-function parallel compilation with Union-Find local type inference,
//!              bounds-checked arrays, `sret` aggregate returns, `match` destructuring,
//!              `for a..b` / `a..=b`, references & auto-deref.
//!   - Stage C: 1-thread-per-instruction dense bytecode packing and `OP_CALL` relocation.

use std::collections::HashMap;
use std::time::Instant;

use crate::bytecode::{ERR_NONE, ERR_UNKNOWN_TRAIT, FnCompileResult, SCAN_TG_SIZE, Token, error_name};
use crate::compiler::{CompileError, CompiledFn, CompiledProgram};
use crate::ir::{
    ConstDef, EnumDef, FE_MAX_ENUM_VARIANTS, FE_MAX_FN_PARAMS, FE_MAX_STRUCT_FIELDS, FN_FLAG_HAS_SRET, FeFnHeader,
    FeParams, FieldDef, FrontendOutput, FrontendTimings, ImplHeader, MethodInfo, StructDef, TraitDef, TypeDesc,
    VariantDef,
};
use crate::lexer_fast::{self, LEGACY_LEX_KERNELS};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, encode_scan_u32, scan_u32_total};
use crate::{SHADER_COMMON, SHADER_LEXER, SHADER_SCAN};

mod gpu_suite;
mod rodata;
#[cfg(test)]
mod tests;

pub use gpu_suite::{run_frontend_tests, run_track3b_tests};
pub use rodata::{extract_string_rodata, synthesize_trait_fns};

/// Concatenated modular Metal shader source for the 15-kernel GPU Rust frontend.
pub const SHADER_FRONTEND: &str = concat!(
    include_str!("../shaders/frontend/defs.metal"),
    "\n",
    include_str!("../shaders/frontend/types.metal"),
    "\n",
    include_str!("../shaders/frontend/extract_types.metal"),
    "\n",
    include_str!("../shaders/frontend/extract_items.metal"),
    "\n",
    include_str!("../shaders/frontend/state_uf.metal"),
    "\n",
    include_str!("../shaders/frontend/builtins_eq.metal"),
    "\n",
    include_str!("../shaders/frontend/builtins_seq.metal"),
    "\n",
    include_str!("../shaders/frontend/builtins_str_iter.metal"),
    "\n",
    include_str!("../shaders/frontend/builtins_str_ops.metal"),
    "\n",
    include_str!("../shaders/frontend/builtins_dispatch.metal"),
    "\n",
    include_str!("../shaders/frontend/expr_ops.metal"),
    "\n",
    include_str!("../shaders/frontend/expr_operand_ident.metal"),
    "\n",
    include_str!("../shaders/frontend/expr_operand.metal"),
    "\n",
    include_str!("../shaders/frontend/expr_dot_str.metal"),
    "\n",
    include_str!("../shaders/frontend/expr_dot.metal"),
    "\n",
    include_str!("../shaders/frontend/expr_comma.metal"),
    "\n",
    include_str!("../shaders/frontend/expr_close.metal"),
    "\n",
    include_str!("../shaders/frontend/expr.metal"),
    "\n",
    include_str!("../shaders/frontend/pat_bind.metal"),
    "\n",
    include_str!("../shaders/frontend/stmt_match.metal"),
    "\n",
    include_str!("../shaders/frontend/stmt_let.metal"),
    "\n",
    include_str!("../shaders/frontend/stmt_for.metal"),
    "\n",
    include_str!("../shaders/frontend/stmt_assign.metal"),
    "\n",
    include_str!("../shaders/frontend/compile_fn.metal"),
);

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
