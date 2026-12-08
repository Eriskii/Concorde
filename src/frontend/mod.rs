//! Extensible GPU frontend: structs, enums, match, arrays, references, methods, and Union-Find typing (Track 1).
//!
//! Executes a multi-stage Apple Metal compute pipeline over flat GPU SoA tables:
//!   - Stage A: Parallel item discovery (`struct`, `enum`, `const`, `impl`, `fn` & methods),
//!              lock-free symbol table registration, constant evaluation, and inline aggregate layout.
//!   - Stage B: Per-function parallel compilation with Union-Find local type inference,
//!              bounds-checked arrays, `sret` aggregate returns, `match` destructuring,
//!              `for a..b` / `a..=b`, references & auto-deref.
//!   - Stage C: 1-thread-per-instruction dense bytecode packing and `OP_CALL` relocation.

use std::time::Instant;

use crate::bytecode::Token;
use crate::compiler::{CompileError, CompiledProgram};
use crate::ir::FrontendOutput;
use crate::lexer_fast::{self, LEGACY_LEX_KERNELS};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::SCAN_KERNELS;
use crate::{SHADER_COMMON, SHADER_LEXER, SHADER_SCAN};

mod gpu_suite;
mod pipeline;
mod rodata;
#[cfg(test)]
mod tests;

pub use gpu_suite::{run_frontend_tests, run_track3b_tests};
use pipeline::empty_output;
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
    include_str!("../shaders/frontend/stmt_rbrace.metal"),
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
}
