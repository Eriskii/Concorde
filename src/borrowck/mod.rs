//! GPU Datalog Borrow Checker (Polonius-style parallel ownership, move, & aliasing verifier) (Track 3D).
//!
//! Runs completely in parallel across all functions on the Apple Metal GPU over the flat GPU token
//! stream `(tokens, brace_depth)` via two core passes preceded by parallel item discovery:
//!
//! - **Stage B0** (`bck_mark_items`, `bck_scatter_u32`, `bck_register_noncopy_types`, `bck_extract_fn_spans`):
//!   Discovers non-Copy `struct`/`enum` types, explicit `#[derive(Copy)]` types, `impl` method
//!   receiver kinds (`&self` / `&mut self` / `self`), ref/non-Copy function return kinds, and
//!   top-level / `impl` function spans in parallel.
//! - **Pass B1** (`bck_extract_facts`):
//!   1 GPU thread per function constructs a compact per-function CFG (`BckFnFacts`: up to 128
//!   program points, 48 variables as 64-bit bitmasks, 32 active loans as 32-bit bitmasks, 256 CFG
//!   edges, 64 origin subset constraints).
//! - **Pass B2** (`bck_solve_polonius`):
//!   1 GPU thread per function solves the Polonius Datalog fixed-point equations using single-instruction
//!   64-bit/32-bit bitwise joins:
//!   1. Origin subset closure (`origin_loans[to] |= origin_loans[from]`)
//!   2. Backward NLL liveness (`live_in[p] = use[p] | (live_out[p] & ~def[p])`)
//!   3. Forward Polonius loan propagation (`loan_live_in[to] |= loan_live_out[from] & active_origins[to]`)
//!   4. Forward move-state propagation (`moved_out[p] = ((moved_in[p] & ~reinit[p]) | moved[p]) & move_mask`)
//!   5. Error rule evaluation (`ERR_USE_AFTER_MOVE`, `ERR_BORROW_CONFLICT`, `ERR_DANGLING_REF`)

#![allow(dead_code)]

use crate::bytecode::{
    ERR_NONE, SCAN_TG_SIZE, TOK_HASH, TOK_IDENT, TOK_KW_ENUM, TOK_KW_FN, TOK_KW_STRUCT, TOK_LBRACKET, TOK_RBRACE,
    TOK_RBRACKET, TOK_SEMI, Token, error_name,
};
use crate::compiler::CompileError;
use crate::lexer_fast::{self, LEGACY_LEX_KERNELS};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, encode_scan_u32, scan_u32_total};
use crate::{SHADER_COMMON, SHADER_LEXER, SHADER_SCAN};

mod extract_ctrl;
mod extract_rbrace;
mod extract_stmt;
mod helpers;
mod scan_expr;
mod solve;
#[cfg(test)]
mod tests;

use extract_ctrl::cpu_extract_single_fn;
use helpers::{cpu_compute_brace_depth, cpu_extract_fn_span, cpu_hashset_contains, cpu_hashset_insert};
use solve::cpu_solve_polonius;

/// Metal compute shader source for the GPU Polonius Datalog borrow checker.
/// Concatenated modular Metal shader source for the GPU Polonius borrow checker.
pub const SHADER_BORROWCK: &str = concat!(
    include_str!("../shaders/borrowck/defs.metal"),
    "\n",
    include_str!("../shaders/borrowck/parse_helpers.metal"),
    "\n",
    include_str!("../shaders/borrowck/scan_expr.metal"),
    "\n",
    include_str!("../shaders/borrowck/extract_stmt.metal"),
    "\n",
    include_str!("../shaders/borrowck/extract_ctrl.metal"),
    "\n",
    include_str!("../shaders/borrowck/solve_polonius.metal"),
);

/// All Metal compute kernel entry points defined in `src/shaders/borrowck.metal`.
pub const BORROWCK_KERNELS: &[&str] = &[
    "bck_brace_depth_deltas",
    "bck_mark_items",
    "bck_scatter_u32",
    "bck_register_noncopy_types",
    "bck_extract_fn_spans",
    "bck_extract_facts",
    "bck_solve_polonius",
];

// --- Limits & Constants (mirrored 1:1 with `src/shaders/borrowck.metal`) ---

pub const BCK_MAX_POINTS: usize = 128;
pub const BCK_MAX_VARS: usize = 48;
pub const BCK_MAX_LOANS: usize = 32;
pub const BCK_MAX_EDGES: usize = 256;
pub const BCK_MAX_SUBSETS: usize = 64;
const BCK_MAX_CTRL_DEPTH: usize = 24;
const BCK_MAX_CALL_DEPTH: usize = 16;

const BCK_INVALID_U32: u32 = 0xFFFF_FFFF;
const BCK_NO_VAR: u32 = 0xFF;
const BCK_NO_PT: u32 = 0xFF;

const BCK_FN_RETURNS_REF: u32 = 1 << 0;
const BCK_FN_IS_METHOD: u32 = 1 << 1;
const BCK_FN_SKIPPED: u32 = 1 << 2;
const BCK_FN_SELF_COPY: u32 = 1 << 3;

const BCK_RET_VAR_MASK: u32 = 0xFF;
const BCK_RET_DIRECT_LOCAL_REF: u32 = 1 << 8;
const BCK_RET_IMMEDIATE_CONFLICT: u32 = 1 << 9;
const BCK_RET_IMMEDIATE_DANGLING: u32 = 1 << 10;
const BCK_RET_IMMEDIATE_UAM: u32 = 1 << 11;

const BCK_TY_IS_REF: u32 = 1 << 0;
const BCK_TY_IS_MUT_REF: u32 = 1 << 1;
const BCK_TY_IS_MOVE: u32 = 1 << 2;

const BCK_RECV_NONE: u32 = 0;
const BCK_RECV_REF: u32 = 1;
const BCK_RECV_MUT_REF: u32 = 2;
const BCK_RECV_VALUE: u32 = 3;

const BCK_FNRET_NONE: u32 = 0;
const BCK_FNRET_REF: u32 = 1;
const BCK_FNRET_MOVE: u32 = 2;

const BCK_CTRL_FN: u32 = 0;
const BCK_CTRL_BLOCK: u32 = 1;
const BCK_CTRL_IF_THEN: u32 = 2;
const BCK_CTRL_IF_ELSE: u32 = 3;
const BCK_CTRL_LOOP: u32 = 4;
const BCK_CTRL_MATCH: u32 = 5;
const BCK_CTRL_MATCH_ARM: u32 = 6;

// Verified FNV-1a 32-bit identifier hashes (identical to `borrowck.metal`)
const BCK_HASH_VEC: u32 = 0xd5ba_e885;
const BCK_HASH_BOX: u32 = 0xd5cb_7ed2;
const BCK_HASH_STRING: u32 = 0x604f_4858;
const BCK_HASH_HASHMAP: u32 = 0x10ed_206d;
const BCK_HASH_HASHSET: u32 = 0xfb4f_da57;
const BCK_HASH_BTREEMAP: u32 = 0x558a_dd41;
const BCK_HASH_BTREESET: u32 = 0x9f37_5cf3;
const BCK_HASH_COPY: u32 = 0x658f_3664;
const BCK_HASH_DERIVE: u32 = 0x66b5_c436;
const BCK_HASH_SELF: u32 = 0x645b_a277;
const BCK_HASH_SELF_TY: u32 = 0xe489_8197;
const BCK_HASH_VEC_MAC: u32 = 0x7330_50e5;

const BCK_HASH_I64: u32 = 0xc69b_2266;
const BCK_HASH_U64: u32 = 0x79fa_e712;
const BCK_HASH_I32: u32 = 0xcaa7_f4a5;
const BCK_HASH_U32: u32 = 0x05f3_74b1;
const BCK_HASH_I16: u32 = 0x56a2_c0db;
const BCK_HASH_U16: u32 = 0x79ee_1b1f;
const BCK_HASH_I8: u32 = 0x9338_fbb4;
const BCK_HASH_U8: u32 = 0x0b42_b2f8;
const BCK_HASH_ISIZE: u32 = 0x298e_017d;
const BCK_HASH_USIZE: u32 = 0x6b9c_7a61;
const BCK_HASH_F32: u32 = 0x8437_5ec4;
const BCK_HASH_F64: u32 = 0x0043_5aeb;
const BCK_HASH_BOOL: u32 = 0xc894_953d;
const BCK_HASH_CHAR: u32 = 0xa84c_031d;

const BCK_HASH_PUSH: u32 = 0x876f_ffdd;
const BCK_HASH_POP: u32 = 0x5133_5fd0;
const BCK_HASH_CLEAR: u32 = 0x5c6e_1222;
const BCK_HASH_INSERT: u32 = 0xc6a3_9628;
const BCK_HASH_REMOVE: u32 = 0xdb92_15fd;
const BCK_HASH_SORT: u32 = 0x042b_c8d1;
const BCK_HASH_EXTEND: u32 = 0xaa7d_7949;
const BCK_HASH_SWAP: u32 = 0x64ed_874e;
const BCK_HASH_REVERSE: u32 = 0x2150_6c05;
const BCK_HASH_FILL: u32 = 0xb1ea_6248;
const BCK_HASH_AS_MUT_SLICE: u32 = 0x68c0_f791;
const BCK_HASH_SPLIT_AT_MUT: u32 = 0xa95e_3cbc;
const BCK_HASH_GET_MUT: u32 = 0x4f8c_06ae;
const BCK_HASH_EXTEND_FROM_SLICE: u32 = 0xfd0c_af53;
const BCK_HASH_CHUNKS_MUT: u32 = 0x3dc6_ed7a;
const BCK_HASH_CHUNKS_EXACT: u32 = 0x58ae_5b97;
const BCK_HASH_CHUNKS_EXACT_MUT: u32 = 0x862c_a3ee;
const BCK_HASH_ROTATE_LEFT: u32 = 0x2839_d9c6;
const BCK_HASH_ROTATE_RIGHT: u32 = 0xd4e9_0c7b;
const BCK_HASH_SWAP_REMOVE: u32 = 0xa410_a1af;
const BCK_HASH_DEDUP: u32 = 0xe91c_f76f;
const BCK_HASH_PUSH_BACK: u32 = 0xd87b_08d5;
const BCK_HASH_PUSH_FRONT: u32 = 0x869b_9bc1;
const BCK_HASH_POP_FRONT: u32 = 0xcd40_a8e0;
const BCK_HASH_POP_FIRST: u32 = 0xec1f_e6d9;
const BCK_HASH_POP_LAST: u32 = 0xe97a_8ee1;
const BCK_HASH_RETAIN: u32 = 0x88bc_c57c;
const BCK_HASH_INSERT_STR: u32 = 0x3890_0360;
const BCK_HASH_SPLIT_OFF: u32 = 0x5794_ed79;
const BCK_HASH_APPEND: u32 = 0x0699_82e1;
const BCK_HASH_PUSH_STR: u32 = 0x5ed1_d569;
const BCK_HASH_TRUNCATE: u32 = 0x423c_87b7;
const BCK_HASH_RESERVE: u32 = 0x2729_1b4b;
const BCK_HASH_RESIZE: u32 = 0xd17c_b9a1;
const BCK_HASH_ENTRY: u32 = 0xcac3_d793;
const BCK_HASH_ENTRY_GET_MUT: u32 = 0x9075_c5b1;
const BCK_HASH_ENTRY_INSERT_MUT: u32 = 0x2a46_da0c;
const BCK_HASH_POP_BACK: u32 = 0xff8b_d52a;
const BCK_HASH_FRONT_MUT: u32 = 0x5ebd_4079;
const BCK_HASH_BACK_MUT: u32 = 0x356b_5cdf;
const BCK_HASH_ITER: u32 = 0xba38_5e67;
const BCK_HASH_ITER_MUT: u32 = 0xfd69_e41e;
const BCK_HASH_BYTES: u32 = 0x65b1_d004;
const BCK_HASH_CHARS: u32 = 0x5da9_662a;
const BCK_HASH_LINES: u32 = 0xe1e4_263c;
const BCK_HASH_SPLIT_WHITESPACE: u32 = 0xb87f_8961;
const BCK_HASH_SPLIT: u32 = 0x87b8_2de3;
const BCK_HASH_WINDOWS: u32 = 0xd597_26ea;
const BCK_HASH_CHUNKS: u32 = 0x5e0e_1da3;

const BCK_HASH_PRINTLN: u32 = 0x18bf_f8a6;
const BCK_HASH_EPRINTLN: u32 = 0xf275_020d;
const BCK_HASH_PRINT: u32 = 0x1637_8a88;
const BCK_HASH_EPRINT: u32 = 0x6e4f_9a47;
const BCK_HASH_FORMAT: u32 = 0xb99d_8552;
const BCK_HASH_ASSERT: u32 = 0xa565_5c7b;
const BCK_HASH_ASSERT_EQ: u32 = 0xd1be_88ee;
const BCK_HASH_ASSERT_NE: u32 = 0xb5ad_13b9;
const BCK_HASH_DBG: u32 = 0xc64c_b42c;
const BCK_HASH_ERIS_WRITE_I64: u32 = 0xe5db_0862;
const BCK_HASH_ERIS_FMT_PUSH: u32 = 0xbbaa_532d;
const BCK_HASH_ERIS_VEC_STRIDE: u32 = 0x8bd4_7df3;
const BCK_HASH_ERIS_VEC_LOAD: u32 = 0xdc2c_715e;
const BCK_HASH_ERIS_VEC_STORE: u32 = 0xe9cb_40af;

// --- Flat `#[repr(C)]` GPU Structs (1:1 parity with `src/shaders/borrowck.metal`) ---

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BckFnSpan {
    pub start_tok: u32,
    pub end_tok: u32,
    pub body_tok: u32,
    pub name_tok: u32,
    pub name_hash: u32,
    pub flags: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct BckParams {
    num_tokens: u32,
    num_fns: u32,
    noncopy_mask: u32,
    copy_mask: u32,
    method_mask: u32,
    ref_fn_mask: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BckFnResult {
    pub error_code: u32,
    pub error_tok: u32,
    pub num_points: u32,
    pub num_vars: u32,
    pub num_loans: u32,
    pub num_edges: u32,
    pub liveness_iters: u32,
    pub solver_iters: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BckFnFacts {
    pub pt_use: [u64; BCK_MAX_POINTS],
    pub pt_def: [u64; BCK_MAX_POINTS],
    pub pt_mutated: [u64; BCK_MAX_POINTS],
    pub pt_moved: [u64; BCK_MAX_POINTS],
    pub pt_reinit: [u64; BCK_MAX_POINTS],
    pub pt_borrow_imm: [u64; BCK_MAX_POINTS],
    pub pt_borrow_mut: [u64; BCK_MAX_POINTS],

    pub var_is_move_mask: u64,
    pub var_is_param_ref_mask: u64,
    pub var_is_ref_mask: u64,
    pub var_is_mut_ref_mask: u64,

    pub pt_loan_issued: [u32; BCK_MAX_POINTS],
    pub pt_tok: [u32; BCK_MAX_POINTS],
    pub pt_ret_info: [u32; BCK_MAX_POINTS],

    pub loan_var: [u32; BCK_MAX_LOANS],
    pub loan_tok: [u32; BCK_MAX_LOANS],
    pub var_init_loans: [u32; BCK_MAX_VARS],

    pub edges: [u32; BCK_MAX_EDGES],
    pub subsets: [u32; BCK_MAX_SUBSETS],

    pub loan_mut_mask: u32,
    pub loan_local_mask: u32,
    pub num_points: u32,
    pub num_vars: u32,
    pub num_loans: u32,
    pub num_edges: u32,
    pub num_subsets: u32,
    pub fn_flags: u32,
    pub early_err_code: u32,
    pub early_err_tok: u32,
}

impl Default for BckFnFacts {
    fn default() -> Self {
        Self {
            pt_use: [0; BCK_MAX_POINTS],
            pt_def: [0; BCK_MAX_POINTS],
            pt_mutated: [0; BCK_MAX_POINTS],
            pt_moved: [0; BCK_MAX_POINTS],
            pt_reinit: [0; BCK_MAX_POINTS],
            pt_borrow_imm: [0; BCK_MAX_POINTS],
            pt_borrow_mut: [0; BCK_MAX_POINTS],
            var_is_move_mask: 0,
            var_is_param_ref_mask: 0,
            var_is_ref_mask: 0,
            var_is_mut_ref_mask: 0,
            pt_loan_issued: [0; BCK_MAX_POINTS],
            pt_tok: [0; BCK_MAX_POINTS],
            pt_ret_info: [BCK_NO_VAR; BCK_MAX_POINTS],
            loan_var: [BCK_NO_VAR; BCK_MAX_LOANS],
            loan_tok: [0; BCK_MAX_LOANS],
            var_init_loans: [0; BCK_MAX_VARS],
            edges: [0; BCK_MAX_EDGES],
            subsets: [0; BCK_MAX_SUBSETS],
            loan_mut_mask: 0,
            loan_local_mask: 0,
            num_points: 0,
            num_vars: 0,
            num_loans: 0,
            num_edges: 0,
            num_subsets: 0,
            fn_flags: 0,
            early_err_code: ERR_NONE,
            early_err_tok: 0,
        }
    }
}

/// Compile-time layout assertions guaranteeing exact byte-for-byte parity with `borrowck.metal`.
const _: () = {
    assert!(std::mem::size_of::<BckFnSpan>() == 32);
    assert!(std::mem::align_of::<BckFnSpan>() == 4);
    assert!(std::mem::size_of::<BckParams>() == 32);
    assert!(std::mem::align_of::<BckParams>() == 4);
    assert!(std::mem::size_of::<BckFnResult>() == 32);
    assert!(std::mem::align_of::<BckFnResult>() == 4);
    assert!(std::mem::size_of::<BckFnFacts>() == 10_504);
    assert!(std::mem::align_of::<BckFnFacts>() == 8);
};

// --- Public GPU Borrow Checker API ---

/// Result of running the GPU Polonius-style Datalog borrow checker.
#[derive(Debug, Clone)]
pub struct BorrowCheckResult {
    pub errors: Vec<CompileError>,
    pub functions_checked: usize,
    pub gpu_ms: f64,
}

/// Standalone Apple Metal GPU Polonius-Style Datalog Borrow Checker.
pub struct GpuBorrowChecker {
    ctx: MetalContext,
}

impl GpuBorrowChecker {
    /// Compile modular `scan`, `lexer`, and `borrowck` Metal libraries into a standalone `MetalContext`.
    pub fn new() -> Result<Self, String> {
        let mut ctx = MetalContext::empty()?;
        ctx.add_library("scan", &[("common.metal", SHADER_COMMON), ("scan.metal", SHADER_SCAN)], SCAN_KERNELS)?;
        ctx.add_library(
            "lexer",
            &[("common.metal", SHADER_COMMON), ("lexer.metal", SHADER_LEXER)],
            LEGACY_LEX_KERNELS,
        )?;
        ctx.add_library(
            "borrowck",
            &[("common.metal", SHADER_COMMON), ("borrowck.metal", SHADER_BORROWCK)],
            BORROWCK_KERNELS,
        )?;
        Ok(Self { ctx })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    /// Compute exclusive brace nesting depths for a GPU token buffer using `bck_brace_depth_deltas`.
    pub fn compute_brace_depth(ctx: &MetalContext, tokens: &GpuBuffer<Token>) -> Result<(GpuBuffer<u32>, f64), String> {
        let num_tokens = tokens.len();
        if num_tokens == 0 {
            return Ok((ctx.alloc_zeroed::<u32>(1)?, 0.0));
        }
        let num_tokens_u32 = num_tokens as u32;
        let deltas = ctx.alloc_buffer::<u32>(num_tokens)?;
        let depth = ctx.alloc_buffer::<u32>(num_tokens)?;

        let batch = ctx.begin_batch()?;
        batch.bind_pipeline(ctx.pipeline("bck_brace_depth_deltas"));
        batch.set_buffer(0, tokens);
        batch.set_buffer(1, &deltas);
        batch.set_bytes(2, &num_tokens_u32);
        batch.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let _scan_scratch = encode_scan_u32(ctx, &batch, &deltas, &depth, num_tokens)?;
        let gpu_ms = batch.commit_and_wait()?;
        Ok((depth, gpu_ms))
    }

    /// Cold-start lex and borrow-check raw UTF-8 Rust source bytes on the Metal GPU.
    pub fn check_source(&self, src: &[u8]) -> Result<BorrowCheckResult, String> {
        if src.is_empty() {
            return Ok(BorrowCheckResult { errors: Vec::new(), functions_checked: 0, gpu_ms: 0.0 });
        }
        let lex_out = lexer_fast::lex_legacy(&self.ctx, src)?;
        if lex_out.num_tokens == 0 {
            return Ok(BorrowCheckResult { errors: Vec::new(), functions_checked: 0, gpu_ms: lex_out.gpu_ms });
        }
        let (brace_depth, bd_ms) = Self::compute_brace_depth(&self.ctx, &lex_out.tokens)?;
        let mut res = Self::check_tokens_on_ctx(&self.ctx, src, &lex_out.tokens, &brace_depth)?;
        res.gpu_ms += lex_out.gpu_ms + bd_ms;
        Ok(res)
    }

    /// Borrow-check an already-tokenized GPU buffer pair `(tokens, brace_depth)` on this context.
    pub fn check_tokens(
        &self,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        brace_depth: &GpuBuffer<u32>,
    ) -> Result<BorrowCheckResult, String> {
        Self::check_tokens_on_ctx(&self.ctx, src, tokens, brace_depth)
    }

    /// Run the full GPU Polonius Datalog borrow checker on any unified `MetalContext` containing
    /// `SCAN_KERNELS` and `BORROWCK_KERNELS`.
    pub fn check_tokens_on_ctx(
        ctx: &MetalContext,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        brace_depth: &GpuBuffer<u32>,
    ) -> Result<BorrowCheckResult, String> {
        Self::check_tokens_with_copy_types_on_ctx(ctx, src, tokens, brace_depth, &[])
    }

    /// Run the full GPU Polonius Datalog borrow checker with additional `#[derive(Copy)]` type
    /// FNV-1a hashes preserved across preprocessing/attribute stripping.
    pub fn check_tokens_with_copy_types_on_ctx(
        ctx: &MetalContext,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        brace_depth: &GpuBuffer<u32>,
        extra_copy_hashes: &[u32],
    ) -> Result<BorrowCheckResult, String> {
        let num_tokens = tokens.len();
        if num_tokens == 0 {
            return Ok(BorrowCheckResult { errors: Vec::new(), functions_checked: 0, gpu_ms: 0.0 });
        }
        let num_tokens_u32 = num_tokens as u32;

        // --- Batch 1: Parallel item marking & exclusive prefix sums (non-Copy types, Copy types, fns) ---
        let noncopy_flags = ctx.alloc_buffer::<u32>(num_tokens)?;
        let copy_flags = ctx.alloc_buffer::<u32>(num_tokens)?;
        let fn_flags = ctx.alloc_buffer::<u32>(num_tokens)?;

        let noncopy_indices = ctx.alloc_buffer::<u32>(num_tokens)?;
        let copy_indices = ctx.alloc_buffer::<u32>(num_tokens)?;
        let fn_indices = ctx.alloc_buffer::<u32>(num_tokens)?;

        let batch1 = ctx.begin_batch()?;
        batch1.bind_pipeline(ctx.pipeline("bck_mark_items"));
        batch1.set_buffer(0, tokens);
        batch1.set_buffer(1, brace_depth);
        batch1.set_buffer(2, &noncopy_flags);
        batch1.set_buffer(3, &copy_flags);
        batch1.set_buffer(4, &fn_flags);
        batch1.set_bytes(5, &num_tokens_u32);
        batch1.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let nc_scan = encode_scan_u32(ctx, &batch1, &noncopy_flags, &noncopy_indices, num_tokens)?;
        let cp_scan = encode_scan_u32(ctx, &batch1, &copy_flags, &copy_indices, num_tokens)?;
        let fn_scan = encode_scan_u32(ctx, &batch1, &fn_flags, &fn_indices, num_tokens)?;

        let gpu_ms_1 = batch1.commit_and_wait()?;
        let num_noncopy = scan_u32_total(&nc_scan) as usize;
        let num_copy = scan_u32_total(&cp_scan) as usize;
        let num_fns = scan_u32_total(&fn_scan) as usize;

        if num_fns == 0 {
            return Ok(BorrowCheckResult { errors: Vec::new(), functions_checked: 0, gpu_ms: gpu_ms_1 });
        }

        // --- Batch 2: Scatter + Type/Method/Span Tables + Pass B1 (Extract) + Pass B2 (Polonius Solve) ---
        // Every buffer allocated with len >= 1 (zero nullptr bindings for strict Apple M5 AGX safety).
        let nc_cap = (num_noncopy * 4).next_power_of_two().max(64);
        let cp_cap = ((num_copy + extra_copy_hashes.len()) * 4).next_power_of_two().max(64);
        let method_cap = (num_fns * 4).next_power_of_two().max(64);
        let fn_ret_cap = (num_fns * 4).next_power_of_two().max(64);

        let nc_toks = ctx.alloc_zeroed::<u32>(num_noncopy.max(1))?;
        let cp_toks = ctx.alloc_zeroed::<u32>(num_copy.max(1))?;
        let fn_toks = ctx.alloc_zeroed::<u32>(num_fns)?;

        let nc_hashes = ctx.alloc_zeroed::<u32>(nc_cap)?;
        let mut cp_hashes = ctx.alloc_zeroed::<u32>(cp_cap)?;
        let cp_mask_u32 = (cp_cap - 1) as u32;
        if !extra_copy_hashes.is_empty() {
            let slice = cp_hashes.as_mut_slice();
            for &h in extra_copy_hashes {
                cpu_hashset_insert(slice, cp_mask_u32, h);
            }
        }
        let method_hashes = ctx.alloc_zeroed::<u32>(method_cap)?;
        let method_kinds = ctx.alloc_zeroed::<u32>(method_cap)?;
        let fn_ret_hashes = ctx.alloc_zeroed::<u32>(fn_ret_cap)?;
        let fn_ret_kinds = ctx.alloc_zeroed::<u32>(fn_ret_cap)?;

        let fn_spans = ctx.alloc_zeroed::<BckFnSpan>(num_fns)?;
        let all_facts = ctx.alloc_buffer::<BckFnFacts>(num_fns)?;
        let results_buf = ctx.alloc_zeroed::<BckFnResult>(num_fns)?;

        let params = BckParams {
            num_tokens: num_tokens_u32,
            num_fns: num_fns as u32,
            noncopy_mask: (nc_cap - 1) as u32,
            copy_mask: cp_mask_u32,
            method_mask: (method_cap - 1) as u32,
            ref_fn_mask: (fn_ret_cap - 1) as u32,
            pad0: 0,
            pad1: 0,
        };
        let num_fns_u32 = num_fns as u32;
        let zero_u32 = 0u32;

        let batch2 = ctx.begin_batch()?;

        if num_copy > 0 {
            batch2.bind_pipeline(ctx.pipeline("bck_scatter_u32"));
            batch2.set_buffer(0, &copy_flags);
            batch2.set_buffer(1, &copy_indices);
            batch2.set_buffer(2, &cp_toks);
            batch2.set_bytes(3, &num_tokens_u32);
            batch2.dispatch_threads(num_tokens, SCAN_TG_SIZE);

            let num_cp_u32 = num_copy as u32;
            batch2.bind_pipeline(ctx.pipeline("bck_register_noncopy_types"));
            batch2.set_buffer(0, tokens);
            batch2.set_buffer(1, &cp_toks);
            batch2.set_buffer(2, &cp_hashes);
            batch2.set_bytes(3, &num_cp_u32);
            batch2.set_bytes(4, &cp_mask_u32);
            batch2.set_bytes(5, &num_tokens_u32);
            batch2.set_buffer(6, &nc_hashes);
            batch2.set_bytes(7, &zero_u32);
            batch2.dispatch_threads(num_copy, SCAN_TG_SIZE);
        }

        if num_noncopy > 0 {
            batch2.bind_pipeline(ctx.pipeline("bck_scatter_u32"));
            batch2.set_buffer(0, &noncopy_flags);
            batch2.set_buffer(1, &noncopy_indices);
            batch2.set_buffer(2, &nc_toks);
            batch2.set_bytes(3, &num_tokens_u32);
            batch2.dispatch_threads(num_tokens, SCAN_TG_SIZE);

            let num_nc_u32 = num_noncopy as u32;
            let nc_mask_u32 = (nc_cap - 1) as u32;
            let exclude_mask = if extra_copy_hashes.is_empty() && num_copy == 0 { 0u32 } else { cp_mask_u32 };
            batch2.bind_pipeline(ctx.pipeline("bck_register_noncopy_types"));
            batch2.set_buffer(0, tokens);
            batch2.set_buffer(1, &nc_toks);
            batch2.set_buffer(2, &nc_hashes);
            batch2.set_bytes(3, &num_nc_u32);
            batch2.set_bytes(4, &nc_mask_u32);
            batch2.set_bytes(5, &num_tokens_u32);
            batch2.set_buffer(6, &cp_hashes);
            batch2.set_bytes(7, &exclude_mask);
            batch2.dispatch_threads(num_noncopy, SCAN_TG_SIZE);
        }

        batch2.bind_pipeline(ctx.pipeline("bck_scatter_u32"));
        batch2.set_buffer(0, &fn_flags);
        batch2.set_buffer(1, &fn_indices);
        batch2.set_buffer(2, &fn_toks);
        batch2.set_bytes(3, &num_tokens_u32);
        batch2.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        batch2.bind_pipeline(ctx.pipeline("bck_extract_fn_spans"));
        batch2.set_buffer(0, tokens);
        batch2.set_buffer(1, brace_depth);
        batch2.set_buffer(2, &fn_toks);
        batch2.set_buffer(3, &fn_spans);
        batch2.set_buffer(4, &method_hashes);
        batch2.set_buffer(5, &method_kinds);
        batch2.set_buffer(6, &fn_ret_hashes);
        batch2.set_buffer(7, &fn_ret_kinds);
        batch2.set_buffer(8, &nc_hashes);
        batch2.set_bytes(9, &params);
        batch2.dispatch_threads(num_fns, SCAN_TG_SIZE);

        // Pass B1: Parallel CFG & Polonius Fact Extraction (1 GPU thread per function)
        batch2.bind_pipeline(ctx.pipeline("bck_extract_facts"));
        batch2.set_buffer(0, tokens);
        batch2.set_buffer(1, &fn_spans);
        batch2.set_buffer(2, &nc_hashes);
        batch2.set_buffer(3, &cp_hashes);
        batch2.set_buffer(4, &method_hashes);
        batch2.set_buffer(5, &method_kinds);
        batch2.set_buffer(6, &fn_ret_hashes);
        batch2.set_buffer(7, &fn_ret_kinds);
        batch2.set_buffer(8, &all_facts);
        batch2.set_bytes(9, &params);
        batch2.dispatch_threads(num_fns, 64);

        // Pass B2: Parallel GPU Polonius Datalog Fixed-Point Solver (1 GPU thread per function)
        batch2.bind_pipeline(ctx.pipeline("bck_solve_polonius"));
        batch2.set_buffer(0, &all_facts);
        batch2.set_buffer(1, &results_buf);
        batch2.set_bytes(2, &num_fns_u32);
        batch2.dispatch_threads(num_fns, 64);

        let gpu_ms_2 = batch2.commit_and_wait()?;

        let spans_slice = fn_spans.as_slice();
        let results_slice = results_buf.as_slice();
        let tokens_slice = tokens.as_slice();

        let errors = collect_errors(src, tokens_slice, spans_slice, results_slice);
        let checked = spans_slice.iter().filter(|s| (s.flags & BCK_FN_SKIPPED) == 0).count();

        Ok(BorrowCheckResult { errors, functions_checked: checked, gpu_ms: gpu_ms_1 + gpu_ms_2 })
    }
}

fn collect_errors(src: &[u8], tokens: &[Token], spans: &[BckFnSpan], results: &[BckFnResult]) -> Vec<CompileError> {
    let mut errors = Vec::new();
    for (fid, res) in results.iter().enumerate() {
        if res.error_code != ERR_NONE {
            let sp = spans[fid];
            let fn_name = if (sp.name_tok as usize) < tokens.len() {
                let nt = tokens[sp.name_tok as usize];
                slice_str(src, nt.offset, nt.len)
            } else {
                "<fn>".to_string()
            };
            let err_offset = if (res.error_tok as usize) < tokens.len() {
                tokens[res.error_tok as usize].offset as usize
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
        }
    }
    errors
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

// =============================================================================
// CPU REFERENCE MIRROR (EXACT 1:1 SPEC PARITY WITH `src/shaders/borrowck.metal`)
// =============================================================================

/// Pure-CPU reference Polonius Datalog borrow checker mirroring `src/shaders/borrowck.metal` 1:1.
pub fn check_source_cpu_reference(src: &[u8]) -> Vec<CompileError> {
    if src.is_empty() {
        return Vec::new();
    }
    let raw_toks = lexer_fast::cpu_reference_lex(src);
    if raw_toks.is_empty() {
        return Vec::new();
    }
    let tokens: Vec<Token> =
        raw_toks.into_iter().map(|(kind, offset, len, data, _hi)| Token { kind, offset, len, data }).collect();
    let brace_depth = cpu_compute_brace_depth(&tokens);
    check_tokens_cpu_reference(src, &tokens, &brace_depth)
}

/// Pure-CPU reference Polonius Datalog borrow checker over pre-lexed `(tokens, brace_depth)`.
pub fn check_tokens_cpu_reference(src: &[u8], tokens: &[Token], brace_depth: &[u32]) -> Vec<CompileError> {
    check_tokens_with_copy_types_cpu_reference(src, tokens, brace_depth, &[])
}

/// Pure-CPU reference Polonius Datalog borrow checker with additional `#[derive(Copy)]` type
/// FNV-1a hashes preserved across preprocessing/attribute stripping.
pub fn check_tokens_with_copy_types_cpu_reference(
    src: &[u8],
    tokens: &[Token],
    brace_depth: &[u32],
    extra_copy_hashes: &[u32],
) -> Vec<CompileError> {
    let n = tokens.len();
    if n == 0 {
        return Vec::new();
    }

    let mut noncopy_toks = Vec::new();
    let mut copy_toks = Vec::new();
    let mut fn_toks = Vec::new();

    for gid in 0..n {
        let k = tokens[gid].kind;
        let d = brace_depth[gid];
        if (k == TOK_KW_STRUCT || k == TOK_KW_ENUM) && d == 0 {
            let mut has_copy_derive = false;
            let win_start = gid.saturating_sub(24);
            let mut in_attr = false;
            let mut in_derive = false;
            for p in win_start..gid {
                let pk = tokens[p].kind;
                if pk == TOK_HASH && p + 1 < gid && tokens[p + 1].kind == TOK_LBRACKET {
                    in_attr = true;
                    in_derive = false;
                } else if pk == TOK_RBRACKET {
                    in_attr = false;
                    in_derive = false;
                } else if pk == TOK_RBRACE || pk == TOK_SEMI {
                    has_copy_derive = false;
                    in_attr = false;
                    in_derive = false;
                } else if in_attr && pk == TOK_IDENT && tokens[p].data == BCK_HASH_DERIVE {
                    in_derive = true;
                } else if in_derive && pk == TOK_IDENT && tokens[p].data == BCK_HASH_COPY {
                    has_copy_derive = true;
                }
            }
            if has_copy_derive {
                copy_toks.push(gid as u32);
            } else {
                noncopy_toks.push(gid as u32);
            }
        }
        if k == TOK_KW_FN && (d == 0 || d == 1) {
            fn_toks.push(gid as u32);
        }
    }

    if fn_toks.is_empty() {
        return Vec::new();
    }

    let nc_cap = (noncopy_toks.len() * 4).next_power_of_two().max(64);
    let cp_cap = ((copy_toks.len() + extra_copy_hashes.len()) * 4).next_power_of_two().max(64);
    let method_cap = (fn_toks.len() * 4).next_power_of_two().max(64);
    let fn_ret_cap = (fn_toks.len() * 4).next_power_of_two().max(64);

    let mut nc_hashes = vec![0u32; nc_cap];
    let mut cp_hashes = vec![0u32; cp_cap];
    let mut method_hashes = vec![0u32; method_cap];
    let mut method_kinds = vec![0u32; method_cap];
    let mut fn_ret_hashes = vec![0u32; fn_ret_cap];
    let mut fn_ret_kinds = vec![0u32; fn_ret_cap];

    let nc_mask = (nc_cap - 1) as u32;
    let cp_mask = (cp_cap - 1) as u32;
    let method_mask = (method_cap - 1) as u32;
    let fn_ret_mask = (fn_ret_cap - 1) as u32;

    for &h in extra_copy_hashes {
        cpu_hashset_insert(&mut cp_hashes, cp_mask, h);
    }
    for &kw_tok in &copy_toks {
        let idx = kw_tok as usize + 1;
        if idx < n && tokens[idx].kind == TOK_IDENT {
            cpu_hashset_insert(&mut cp_hashes, cp_mask, tokens[idx].data);
        }
    }
    for &kw_tok in &noncopy_toks {
        let idx = kw_tok as usize + 1;
        if idx < n && tokens[idx].kind == TOK_IDENT {
            let h = tokens[idx].data;
            if !cpu_hashset_contains(&cp_hashes, cp_mask, h) {
                cpu_hashset_insert(&mut nc_hashes, nc_mask, h);
            }
        }
    }

    let mut spans = Vec::with_capacity(fn_toks.len());
    for &start in &fn_toks {
        let sp = cpu_extract_fn_span(
            tokens,
            brace_depth,
            start,
            &nc_hashes,
            nc_mask,
            &mut method_hashes,
            &mut method_kinds,
            method_mask,
            &mut fn_ret_hashes,
            &mut fn_ret_kinds,
            fn_ret_mask,
        );
        spans.push(sp);
    }

    let mut results = Vec::with_capacity(spans.len());
    for &sp in &spans {
        let mut facts = BckFnFacts::default();
        cpu_extract_single_fn(
            tokens,
            sp,
            &nc_hashes,
            nc_mask,
            &cp_hashes,
            cp_mask,
            &method_hashes,
            &method_kinds,
            method_mask,
            &fn_ret_hashes,
            &fn_ret_kinds,
            fn_ret_mask,
            &mut facts,
        );
        results.push(cpu_solve_polonius(&facts));
    }

    collect_errors(src, tokens, &spans, &results)
}
