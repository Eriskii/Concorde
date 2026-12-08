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
    ERR_BORROW_CONFLICT, ERR_DANGLING_REF, ERR_NONE, ERR_USE_AFTER_MOVE, SCAN_TG_SIZE, TOK_AMP, TOK_AMP_AMP,
    TOK_APOSTROPHE, TOK_ARROW, TOK_BANG, TOK_BANG_EQ, TOK_CHAR, TOK_COLON, TOK_COLON_COLON, TOK_COMMA, TOK_DOT,
    TOK_DOT_DOT, TOK_DOT_DOT_EQ, TOK_EQ, TOK_EQ_EQ, TOK_FAT_ARROW, TOK_FLOAT, TOK_GT, TOK_HASH, TOK_IDENT, TOK_INT,
    TOK_INT_I32, TOK_INT_U8, TOK_INT_U32, TOK_INT_U64, TOK_KW_AS, TOK_KW_BREAK, TOK_KW_CONST, TOK_KW_CONTINUE,
    TOK_KW_ELSE, TOK_KW_ENUM, TOK_KW_FALSE, TOK_KW_FN, TOK_KW_FOR, TOK_KW_IF, TOK_KW_IMPL, TOK_KW_IN, TOK_KW_LET,
    TOK_KW_LOOP, TOK_KW_MATCH, TOK_KW_MOD, TOK_KW_MUT, TOK_KW_PUB, TOK_KW_RETURN, TOK_KW_SELF_TY, TOK_KW_SELF_VAL,
    TOK_KW_STRUCT, TOK_KW_TRAIT, TOK_KW_TRUE, TOK_KW_TYPE, TOK_KW_USE, TOK_KW_WHILE, TOK_LBRACE, TOK_LBRACKET,
    TOK_LPAREN, TOK_LT, TOK_PIPE_PIPE, TOK_PLUS, TOK_RBRACE, TOK_RBRACKET, TOK_RPAREN, TOK_SEMI, TOK_SHR, TOK_SHR_EQ,
    TOK_STAR, TOK_STRING, TOK_UNDERSCORE, Token, error_name,
};
use crate::compiler::CompileError;
use crate::lexer_fast::{self, LEGACY_LEX_KERNELS};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, encode_scan_u32, scan_u32_total};
use crate::{SHADER_COMMON, SHADER_LEXER, SHADER_SCAN};

/// Metal compute shader source for the GPU Polonius Datalog borrow checker.
pub const SHADER_BORROWCK: &str = include_str!("shaders/borrowck.metal");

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
const BCK_HASH_PUSH_BACK: u32 = 0xd87b_08d5;
const BCK_HASH_PUSH_FRONT: u32 = 0x869b_9bc1;
const BCK_HASH_POP_FRONT: u32 = 0xcd40_a8e0;
const BCK_HASH_POP_FIRST: u32 = 0xec1f_e6d9;
const BCK_HASH_POP_LAST: u32 = 0xe97a_8ee1;
const BCK_HASH_RETAIN: u32 = 0x88bc_c57c;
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

fn cpu_compute_brace_depth(tokens: &[Token]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut d: u32 = 0;
    for t in tokens {
        out.push(d);
        if t.kind == TOK_LBRACE {
            d = d.wrapping_add(1);
        } else if t.kind == TOK_RBRACE {
            d = d.wrapping_sub(1);
        }
    }
    out
}

#[derive(Clone, Copy, Default)]
struct CpuCtrlFrame {
    kind: u32,
    pt_a: u32,
    pt_b: u32,
    assign_target: u32,
    assign_flags: u32,
    is_tail_ctx: u32,
}

struct CpuExtractCtx {
    var_hashes: [u32; BCK_MAX_VARS],
    var_scopes: [u32; BCK_MAX_VARS],
    var_active_mask: u64,
    scope_depth: u32,
    cur_pt: u32,
    ctrl_sp: usize,
    ctrl: [CpuCtrlFrame; BCK_MAX_CTRL_DEPTH],
}

impl Default for CpuExtractCtx {
    fn default() -> Self {
        Self {
            var_hashes: [0; BCK_MAX_VARS],
            var_scopes: [0; BCK_MAX_VARS],
            var_active_mask: 0,
            scope_depth: 0,
            cur_pt: BCK_NO_PT,
            ctrl_sp: 0,
            ctrl: [CpuCtrlFrame::default(); BCK_MAX_CTRL_DEPTH],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CpuCallFrame {
    arg_imm_mask: u64,
    arg_mut_mask: u64,
    arg_use_mask: u64,
    arg_move_mask: u64,
    paren_depth: u32,
    is_borrow_macro: u32,
    propagate_ref_target: u32,
}

#[inline]
fn cpu_is_self_val(t: Token) -> bool {
    t.kind == TOK_KW_SELF_VAL || (t.kind == TOK_IDENT && t.data == BCK_HASH_SELF)
}

#[inline]
fn cpu_is_self_ty(t: Token) -> bool {
    t.kind == TOK_KW_SELF_TY || (t.kind == TOK_IDENT && t.data == BCK_HASH_SELF_TY)
}

#[inline]
fn cpu_is_primitive_copy_hash(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_I64
            | BCK_HASH_U64
            | BCK_HASH_I32
            | BCK_HASH_U32
            | BCK_HASH_I16
            | BCK_HASH_U16
            | BCK_HASH_I8
            | BCK_HASH_U8
            | BCK_HASH_ISIZE
            | BCK_HASH_USIZE
            | BCK_HASH_F32
            | BCK_HASH_F64
            | BCK_HASH_BOOL
            | BCK_HASH_CHAR
    )
}

#[inline]
fn cpu_is_builtin_noncopy_hash(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_VEC
            | BCK_HASH_BOX
            | BCK_HASH_STRING
            | BCK_HASH_HASHMAP
            | BCK_HASH_HASHSET
            | BCK_HASH_BTREEMAP
            | BCK_HASH_BTREESET
    )
}

#[inline]
fn cpu_is_mutating_std_method(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_PUSH
            | BCK_HASH_POP
            | BCK_HASH_CLEAR
            | BCK_HASH_INSERT
            | BCK_HASH_REMOVE
            | BCK_HASH_SORT
            | BCK_HASH_EXTEND
            | BCK_HASH_SWAP
            | BCK_HASH_REVERSE
            | BCK_HASH_FILL
            | BCK_HASH_AS_MUT_SLICE
            | BCK_HASH_SPLIT_AT_MUT
            | BCK_HASH_GET_MUT
            | BCK_HASH_EXTEND_FROM_SLICE
            | BCK_HASH_CHUNKS_MUT
            | BCK_HASH_PUSH_BACK
            | BCK_HASH_PUSH_FRONT
            | BCK_HASH_POP_FRONT
            | BCK_HASH_POP_BACK
            | BCK_HASH_FRONT_MUT
            | BCK_HASH_BACK_MUT
            | BCK_HASH_POP_FIRST
            | BCK_HASH_POP_LAST
            | BCK_HASH_RETAIN
    )
}

#[inline]
fn cpu_is_borrow_macro_hash(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_PRINTLN
            | BCK_HASH_EPRINTLN
            | BCK_HASH_PRINT
            | BCK_HASH_EPRINT
            | BCK_HASH_FORMAT
            | BCK_HASH_ASSERT
            | BCK_HASH_ASSERT_EQ
            | BCK_HASH_ASSERT_NE
            | BCK_HASH_DBG
    )
}

#[inline]
fn cpu_is_assign_op(k: u32) -> bool {
    (TOK_EQ..=TOK_SHR_EQ).contains(&k)
}

#[inline]
fn cpu_is_binary_op(k: u32) -> bool {
    ((TOK_PLUS..=TOK_PIPE_PIPE).contains(&k) && k != TOK_BANG)
        || k == TOK_KW_AS
        || k == TOK_DOT_DOT
        || k == TOK_DOT_DOT_EQ
}

fn cpu_hashset_insert(table: &mut [u32], mask: u32, key: u32) {
    if key == 0 {
        return;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        if table[slot] == 0 {
            table[slot] = key;
            return;
        }
        if table[slot] == key {
            return;
        }
        slot = (slot + 1) & (mask as usize);
    }
}

fn cpu_hashset_contains(table: &[u32], mask: u32, key: u32) -> bool {
    if key == 0 {
        return false;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        let h = table[slot];
        if h == 0 {
            return false;
        }
        if h == key {
            return true;
        }
        slot = (slot + 1) & (mask as usize);
    }
    false
}

fn cpu_hashmap_insert(keys: &mut [u32], vals: &mut [u32], mask: u32, key: u32, val: u32) {
    if key == 0 {
        return;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        if keys[slot] == 0 {
            keys[slot] = key;
            vals[slot] = val;
            return;
        }
        if keys[slot] == key {
            if val > vals[slot] {
                vals[slot] = val;
            }
            return;
        }
        slot = (slot + 1) & (mask as usize);
    }
}

fn cpu_hashmap_lookup(keys: &[u32], vals: &[u32], mask: u32, key: u32) -> u32 {
    if key == 0 {
        return 0;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        let h = keys[slot];
        if h == 0 {
            return 0;
        }
        if h == key {
            return vals[slot];
        }
        slot = (slot + 1) & (mask as usize);
    }
    0
}

fn cpu_is_noncopy_type_hash(h: u32, nc_hashes: &[u32], nc_mask: u32) -> bool {
    if cpu_is_primitive_copy_hash(h) {
        return false;
    }
    if cpu_is_builtin_noncopy_hash(h) {
        return true;
    }
    cpu_hashset_contains(nc_hashes, nc_mask, h)
}

fn cpu_add_edge(facts: &mut BckFnFacts, from_pt: u32, to_pt: u32) {
    if from_pt as usize >= BCK_MAX_POINTS || to_pt as usize >= BCK_MAX_POINTS {
        return;
    }
    if from_pt == BCK_NO_PT || to_pt == BCK_NO_PT {
        return;
    }
    let e = facts.num_edges as usize;
    if e >= BCK_MAX_EDGES {
        return;
    }
    facts.edges[e] = (from_pt << 8) | to_pt;
    facts.num_edges += 1;
}

fn cpu_alloc_pt(facts: &mut BckFnFacts, tok_idx: u32) -> u32 {
    let p = facts.num_points as usize;
    if p >= BCK_MAX_POINTS {
        return BCK_NO_PT;
    }
    facts.num_points += 1;
    facts.pt_tok[p] = tok_idx;
    facts.pt_ret_info[p] = BCK_NO_VAR;
    p as u32
}

fn cpu_chain_pt(facts: &mut BckFnFacts, ctx: &mut CpuExtractCtx, tok_idx: u32) -> u32 {
    let p = cpu_alloc_pt(facts, tok_idx);
    if p != BCK_NO_PT && ctx.cur_pt != BCK_NO_PT {
        cpu_add_edge(facts, ctx.cur_pt, p);
    }
    ctx.cur_pt = p;
    p
}

fn cpu_add_subset(facts: &mut BckFnFacts, from_v: u32, to_v: u32) {
    if from_v as usize >= BCK_MAX_VARS || to_v as usize >= BCK_MAX_VARS || from_v == to_v {
        return;
    }
    let s = facts.num_subsets as usize;
    if s >= BCK_MAX_SUBSETS {
        return;
    }
    let packed = (from_v << 8) | to_v;
    for i in 0..s {
        if facts.subsets[i] == packed {
            return;
        }
    }
    facts.subsets[s] = packed;
    facts.num_subsets += 1;
}

fn cpu_alloc_loan(facts: &mut BckFnFacts, var_id: u32, is_mut: bool, is_local: bool, tok_idx: u32) -> u32 {
    let l = facts.num_loans as usize;
    if l >= BCK_MAX_LOANS {
        return BCK_INVALID_U32;
    }
    facts.num_loans += 1;
    facts.loan_var[l] = var_id;
    facts.loan_tok[l] = tok_idx;
    if is_mut {
        facts.loan_mut_mask |= 1u32 << l;
    }
    if is_local {
        facts.loan_local_mask |= 1u32 << l;
    }
    l as u32
}

fn cpu_lookup_var(ctx: &CpuExtractCtx, num_vars: u32, name_hash: u32) -> u32 {
    let mut found = BCK_NO_VAR;
    for i in 0..(num_vars as usize) {
        if ((ctx.var_active_mask & (1u64 << i)) != 0) && ctx.var_hashes[i] == name_hash {
            found = i as u32;
        }
    }
    found
}

fn cpu_declare_var(facts: &mut BckFnFacts, ctx: &mut CpuExtractCtx, name_hash: u32) -> u32 {
    let v = if (facts.num_vars as usize) < BCK_MAX_VARS {
        let idx = facts.num_vars;
        facts.num_vars += 1;
        idx
    } else {
        let existing = cpu_lookup_var(ctx, BCK_MAX_VARS as u32, name_hash);
        if existing == BCK_NO_VAR {
            return BCK_NO_VAR;
        }
        existing
    };
    ctx.var_hashes[v as usize] = name_hash;
    ctx.var_scopes[v as usize] = ctx.scope_depth;
    ctx.var_active_mask |= 1u64 << v;
    v
}

fn cpu_pop_scope(ctx: &mut CpuExtractCtx, num_vars: u32) {
    for i in 0..(num_vars as usize) {
        if ((ctx.var_active_mask & (1u64 << i)) != 0) && ctx.var_scopes[i] >= ctx.scope_depth {
            ctx.var_active_mask &= !(1u64 << i);
        }
    }
    if ctx.scope_depth > 0 {
        ctx.scope_depth -= 1;
    }
}

fn cpu_push_ctrl(
    ctx: &mut CpuExtractCtx,
    kind: u32,
    pt_a: u32,
    pt_b: u32,
    assign_target: u32,
    assign_flags: u32,
    is_tail_ctx: u32,
) {
    if ctx.ctrl_sp >= BCK_MAX_CTRL_DEPTH {
        return;
    }
    ctx.ctrl[ctx.ctrl_sp] = CpuCtrlFrame { kind, pt_a, pt_b, assign_target, assign_flags, is_tail_ctx };
    ctx.ctrl_sp += 1;
}

fn cpu_set_ret_var(facts: &mut BckFnFacts, pt: u32, var_id: u32) {
    if pt as usize >= BCK_MAX_POINTS || var_id as usize >= BCK_MAX_VARS {
        return;
    }
    let p = pt as usize;
    facts.pt_ret_info[p] = (facts.pt_ret_info[p] & !BCK_RET_VAR_MASK) | (var_id & BCK_RET_VAR_MASK);
}

fn cpu_skip_angles(tokens: &[Token], pos: usize, limit: usize) -> usize {
    if pos >= limit || tokens[pos].kind != TOK_LT {
        return pos;
    }
    let mut depth = 0u32;
    let mut p = pos;
    while p < limit {
        let k = tokens[p].kind;
        p += 1;
        if k == TOK_LT {
            depth += 1;
        } else if k == TOK_GT {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return p;
            }
        } else if k == TOK_SHR {
            depth = depth.saturating_sub(2);
            if depth == 0 {
                return p;
            }
        } else if k == TOK_SEMI || k == TOK_LBRACE || k == TOK_RBRACE {
            return p;
        }
    }
    p
}

fn cpu_skip_balanced(tokens: &[Token], pos: usize, limit: usize, open_kind: u32, close_kind: u32) -> usize {
    if pos >= limit || tokens[pos].kind != open_kind {
        return pos;
    }
    let mut depth = 0u32;
    let mut p = pos;
    while p < limit {
        let k = tokens[p].kind;
        p += 1;
        if k == open_kind {
            depth += 1;
        } else if k == close_kind {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return p;
            }
        }
    }
    p
}

fn cpu_parse_type_flags(tokens: &[Token], pos: &mut usize, limit: usize, nc_hashes: &[u32], nc_mask: u32) -> u32 {
    let mut flags = 0u32;
    if *pos >= limit {
        return flags;
    }
    let k = tokens[*pos].kind;
    if k == TOK_AMP || k == TOK_AMP_AMP {
        flags |= BCK_TY_IS_REF;
        *pos += 1;
        if *pos < limit && tokens[*pos].kind == TOK_APOSTROPHE {
            *pos += 1;
            if *pos < limit && tokens[*pos].kind == TOK_IDENT {
                *pos += 1;
            }
        }
        if *pos < limit && tokens[*pos].kind == TOK_KW_MUT {
            flags |= BCK_TY_IS_MUT_REF;
            *pos += 1;
        }
        if *pos < limit {
            let ik = tokens[*pos].kind;
            if ik == TOK_LBRACKET {
                *pos = cpu_skip_balanced(tokens, *pos, limit, TOK_LBRACKET, TOK_RBRACKET);
            } else if ik == TOK_LPAREN {
                *pos = cpu_skip_balanced(tokens, *pos, limit, TOK_LPAREN, TOK_RPAREN);
            } else if ik == TOK_IDENT || cpu_is_self_ty(tokens[*pos]) {
                *pos += 1;
                if *pos < limit && tokens[*pos].kind == TOK_LT {
                    *pos = cpu_skip_angles(tokens, *pos, limit);
                }
            }
        }
        return flags;
    }
    if k == TOK_LBRACKET {
        let end_br = cpu_skip_balanced(tokens, *pos, limit, TOK_LBRACKET, TOK_RBRACKET);
        let inner = *pos + 1;
        if inner < end_br {
            let ik = tokens[inner].kind;
            if (ik == TOK_IDENT || cpu_is_self_ty(tokens[inner]))
                && (cpu_is_self_ty(tokens[inner]) || cpu_is_noncopy_type_hash(tokens[inner].data, nc_hashes, nc_mask))
            {
                flags |= BCK_TY_IS_MOVE;
            }
        }
        *pos = end_br;
        return flags;
    }
    if k == TOK_LPAREN {
        let end_p = cpu_skip_balanced(tokens, *pos, limit, TOK_LPAREN, TOK_RPAREN);
        let mut saw_amp = false;
        for scan in (*pos + 1)..end_p {
            let tk = tokens[scan].kind;
            if tk == TOK_AMP || tk == TOK_AMP_AMP {
                saw_amp = true;
            } else if tk == TOK_COMMA {
                saw_amp = false;
            } else if !saw_amp
                && (tk == TOK_IDENT || cpu_is_self_ty(tokens[scan]))
                && (cpu_is_self_ty(tokens[scan]) || cpu_is_noncopy_type_hash(tokens[scan].data, nc_hashes, nc_mask))
            {
                flags |= BCK_TY_IS_MOVE;
            }
        }
        *pos = end_p;
        return flags;
    }
    if k == TOK_IDENT || cpu_is_self_ty(tokens[*pos]) {
        if cpu_is_self_ty(tokens[*pos]) || cpu_is_noncopy_type_hash(tokens[*pos].data, nc_hashes, nc_mask) {
            flags |= BCK_TY_IS_MOVE;
        }
        *pos += 1;
        for _ in 0..4 {
            if *pos + 1 < limit && tokens[*pos].kind == TOK_COLON_COLON {
                *pos += 1;
                if *pos < limit && tokens[*pos].kind == TOK_IDENT {
                    if cpu_is_noncopy_type_hash(tokens[*pos].data, nc_hashes, nc_mask) {
                        flags |= BCK_TY_IS_MOVE;
                    }
                    *pos += 1;
                }
            } else {
                break;
            }
        }
        if *pos < limit && tokens[*pos].kind == TOK_LT {
            *pos = cpu_skip_angles(tokens, *pos, limit);
        }
        return flags;
    }
    if k == TOK_BANG {
        *pos += 1;
    }
    flags
}

fn cpu_find_cond_end(tokens: &[Token], pos: usize, limit: usize, nc_hashes: &[u32], nc_mask: u32) -> usize {
    let mut p = pos;
    let mut paren = 0u32;
    let mut brack = 0u32;
    let mut brace = 0u32;
    while p < limit {
        let k = tokens[p].kind;
        if k == TOK_LPAREN {
            paren += 1;
        } else if k == TOK_RPAREN {
            paren = paren.saturating_sub(1);
        } else if k == TOK_LBRACKET {
            brack += 1;
        } else if k == TOK_RBRACKET {
            brack = brack.saturating_sub(1);
        } else if k == TOK_LBRACE {
            if paren == 0 && brack == 0 && brace == 0 {
                let mut is_struct_lit = false;
                if p > pos {
                    let prev = tokens[p - 1];
                    if (prev.kind == TOK_IDENT && cpu_hashset_contains(nc_hashes, nc_mask, prev.data))
                        || cpu_is_self_ty(prev)
                    {
                        if (p + 2 < limit && tokens[p + 1].kind == TOK_IDENT && tokens[p + 2].kind == TOK_COLON)
                            || (p + 1 < limit && tokens[p + 1].kind == TOK_RBRACE)
                        {
                            is_struct_lit = true;
                        }
                    }
                }
                if !is_struct_lit {
                    return p;
                }
            }
            brace += 1;
        } else if k == TOK_RBRACE {
            if brace > 0 {
                brace -= 1;
            } else {
                return p;
            }
        }
        p += 1;
    }
    p
}

fn cpu_find_stmt_end(tokens: &[Token], pos: usize, limit: usize) -> usize {
    let mut p = pos;
    let mut paren = 0u32;
    let mut brack = 0u32;
    let mut brace = 0u32;
    while p < limit {
        let k = tokens[p].kind;
        if k == TOK_LPAREN {
            paren += 1;
        } else if k == TOK_RPAREN {
            paren = paren.saturating_sub(1);
        } else if k == TOK_LBRACKET {
            brack += 1;
        } else if k == TOK_RBRACKET {
            brack = brack.saturating_sub(1);
        } else if k == TOK_LBRACE {
            brace += 1;
        } else if k == TOK_RBRACE {
            if brace == 0 && paren == 0 && brack == 0 {
                return p;
            }
            brace = brace.saturating_sub(1);
        } else if k == TOK_SEMI && paren == 0 && brack == 0 && brace == 0 {
            return p;
        }
        p += 1;
    }
    p
}

fn cpu_is_tail_after_if(tokens: &[Token], if_tok: usize, limit: usize, nc_hashes: &[u32], nc_mask: u32) -> bool {
    let mut p = if_tok;
    for _ in 0..16 {
        if p >= limit || tokens[p].kind != TOK_KW_IF {
            return false;
        }
        p += 1;
        p = cpu_find_cond_end(tokens, p, limit, nc_hashes, nc_mask);
        if p >= limit || tokens[p].kind != TOK_LBRACE {
            return false;
        }
        p = cpu_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
        if p < limit && tokens[p].kind == TOK_KW_ELSE {
            p += 1;
            if p < limit && tokens[p].kind == TOK_KW_IF {
                continue;
            }
            if p < limit && tokens[p].kind == TOK_LBRACE {
                p = cpu_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
            }
            break;
        }
        break;
    }
    p < limit && tokens[p].kind == TOK_RBRACE
}

fn cpu_range_has_ident(tokens: &[Token], start: usize, end: usize) -> bool {
    tokens[start..end].iter().any(|t| t.kind == TOK_IDENT || t.kind == TOK_KW_SELF_VAL)
}

#[allow(clippy::too_many_arguments)]
fn cpu_extract_fn_span(
    tokens: &[Token],
    brace_depth: &[u32],
    start: u32,
    nc_hashes: &[u32],
    nc_mask: u32,
    method_hashes: &mut [u32],
    method_kinds: &mut [u32],
    method_mask: u32,
    fn_ret_hashes: &mut [u32],
    fn_ret_kinds: &mut [u32],
    fn_ret_mask: u32,
) -> BckFnSpan {
    let n = tokens.len();
    let base_depth = brace_depth[start as usize];
    let mut sp = BckFnSpan {
        start_tok: start,
        end_tok: start,
        body_tok: BCK_INVALID_U32,
        name_tok: start,
        name_hash: 0,
        flags: if base_depth == 1 { BCK_FN_IS_METHOD } else { 0 },
        pad0: 0,
        pad1: 0,
    };

    let mut p = start as usize + 1;
    if p < n && tokens[p].kind == TOK_IDENT {
        sp.name_tok = p as u32;
        sp.name_hash = tokens[p].data;
        p += 1;
    } else {
        sp.flags |= BCK_FN_SKIPPED;
        return sp;
    }

    if p < n && tokens[p].kind == TOK_LT {
        p = cpu_skip_angles(tokens, p, n);
    }

    if p < n && tokens[p].kind == TOK_LPAREN {
        let rp = cpu_skip_balanced(tokens, p, n, TOK_LPAREN, TOK_RPAREN);
        if base_depth == 1 && p + 1 < rp {
            let mut q = p + 1;
            let mut recv_kind = BCK_RECV_NONE;
            if tokens[q].kind == TOK_AMP {
                q += 1;
                if q < rp && tokens[q].kind == TOK_APOSTROPHE {
                    q += 1;
                    if q < rp && tokens[q].kind == TOK_IDENT {
                        q += 1;
                    }
                }
                if q < rp && tokens[q].kind == TOK_KW_MUT {
                    q += 1;
                    if q < rp && cpu_is_self_val(tokens[q]) {
                        recv_kind = BCK_RECV_MUT_REF;
                    }
                } else if q < rp && cpu_is_self_val(tokens[q]) {
                    recv_kind = BCK_RECV_REF;
                }
            } else if tokens[q].kind == TOK_KW_MUT {
                if q + 1 < rp && cpu_is_self_val(tokens[q + 1]) {
                    recv_kind = BCK_RECV_VALUE;
                }
            } else if cpu_is_self_val(tokens[q]) {
                recv_kind = BCK_RECV_VALUE;
            }
            if recv_kind != BCK_RECV_NONE {
                cpu_hashmap_insert(method_hashes, method_kinds, method_mask, sp.name_hash, recv_kind);
            }
        }
        p = rp;
    }

    let mut found_body = false;
    for _ in 0..512 {
        if p >= n {
            break;
        }
        let k = tokens[p].kind;
        if k == TOK_ARROW && p + 1 < n {
            let mut rpos = p + 1;
            let rflags = cpu_parse_type_flags(tokens, &mut rpos, n, nc_hashes, nc_mask);
            if (rflags & BCK_TY_IS_REF) != 0 {
                sp.flags |= BCK_FN_RETURNS_REF;
                cpu_hashmap_insert(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, sp.name_hash, BCK_FNRET_REF);
            } else if (rflags & BCK_TY_IS_MOVE) != 0 {
                cpu_hashmap_insert(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, sp.name_hash, BCK_FNRET_MOVE);
            }
            p = if rpos > p { rpos } else { p + 1 };
            continue;
        } else if k == TOK_LBRACE {
            sp.body_tok = p as u32;
            found_body = true;
            break;
        } else if k == TOK_SEMI {
            sp.flags |= BCK_FN_SKIPPED;
            return sp;
        }
        p += 1;
    }

    if !found_body {
        sp.flags |= BCK_FN_SKIPPED;
        return sp;
    }

    let mut end_tok = (n - 1) as u32;
    for q in (sp.body_tok as usize + 1)..n {
        if tokens[q].kind == TOK_RBRACE && brace_depth[q] == base_depth + 1 {
            end_tok = q as u32;
            break;
        }
    }
    sp.end_tok = end_tok;
    sp
}

#[allow(clippy::too_many_arguments)]
fn cpu_scan_expr(
    tokens: &[Token],
    expr_start: usize,
    expr_end: usize,
    nc_hashes: &[u32],
    nc_mask: u32,
    cp_hashes: &[u32],
    cp_mask: u32,
    method_hashes: &[u32],
    method_kinds: &[u32],
    method_mask: u32,
    fn_ret_hashes: &[u32],
    fn_ret_kinds: &[u32],
    fn_ret_mask: u32,
    facts: &mut BckFnFacts,
    ctx: &CpuExtractCtx,
    pt: u32,
    target_var: u32,
    is_let_init: bool,
    is_ret_expr: bool,
) {
    if pt as usize >= BCK_MAX_POINTS || expr_start >= expr_end {
        return;
    }
    let pt_i = pt as usize;
    let mut s = expr_start;
    let mut e = expr_end;

    for _ in 0..8 {
        if e > s + 1 && tokens[s].kind == TOK_LPAREN && tokens[e - 1].kind == TOK_RPAREN {
            let match_end = cpu_skip_balanced(tokens, s, e, TOK_LPAREN, TOK_RPAREN);
            if match_end == e {
                s += 1;
                e -= 1;
                continue;
            }
        }
        break;
    }
    if s >= e {
        return;
    }

    let mut has_top_binop = false;
    {
        let (mut pd, mut bd, mut cd) = (0u32, 0u32, 0u32);
        let mut exp_val = true;
        for tok in &tokens[s..e] {
            let k = tok.kind;
            if k == TOK_LPAREN {
                pd += 1;
                exp_val = true;
                continue;
            }
            if k == TOK_RPAREN {
                pd = pd.saturating_sub(1);
                exp_val = false;
                continue;
            }
            if k == TOK_LBRACKET {
                bd += 1;
                exp_val = true;
                continue;
            }
            if k == TOK_RBRACKET {
                bd = bd.saturating_sub(1);
                exp_val = false;
                continue;
            }
            if k == TOK_LBRACE {
                cd += 1;
                exp_val = true;
                continue;
            }
            if k == TOK_RBRACE {
                cd = cd.saturating_sub(1);
                exp_val = false;
                continue;
            }
            if pd == 0 && bd == 0 && cd == 0 {
                if !exp_val && cpu_is_binary_op(k) {
                    has_top_binop = true;
                    break;
                }
                if matches!(
                    k,
                    TOK_IDENT
                        | TOK_INT
                        | TOK_STRING
                        | TOK_CHAR
                        | TOK_FLOAT
                        | TOK_INT_U64
                        | TOK_INT_U32
                        | TOK_INT_U8
                        | TOK_INT_I32
                        | TOK_KW_TRUE
                        | TOK_KW_FALSE
                        | TOK_KW_SELF_VAL
                ) {
                    exp_val = false;
                } else {
                    exp_val = true;
                }
            }
        }
    }

    // Shape A: pure borrow `& [mut] place`
    if !has_top_binop && (tokens[s].kind == TOK_AMP || tokens[s].kind == TOK_AMP_AMP) {
        let amp_tok = s as u32;
        let mut p = s + 1;
        let mut is_mut = false;
        if p < e && tokens[p].kind == TOK_KW_MUT {
            is_mut = true;
            p += 1;
        }
        let mut is_reborrow_deref = false;
        if p < e && tokens[p].kind == TOK_STAR {
            is_reborrow_deref = true;
            p += 1;
        }
        if p < e && tokens[p].kind == TOK_LPAREN {
            p += 1;
        }
        if p < e && (tokens[p].kind == TOK_IDENT || cpu_is_self_val(tokens[p])) {
            let h = if cpu_is_self_val(tokens[p]) { BCK_HASH_SELF } else { tokens[p].data };
            let v = cpu_lookup_var(ctx, facts.num_vars, h);
            let after_base = p + 1;
            let has_field_or_idx =
                after_base < e && (tokens[after_base].kind == TOK_DOT || tokens[after_base].kind == TOK_LBRACKET);
            if (v as usize) < BCK_MAX_VARS {
                let vbit = 1u64 << v;
                facts.pt_use[pt_i] |= vbit;
                let v_is_ref = (facts.var_is_ref_mask & vbit) != 0;
                let v_is_param_ref = (facts.var_is_param_ref_mask & vbit) != 0;
                if is_reborrow_deref || (v_is_ref && has_field_or_idx) {
                    if is_mut && v_is_ref && (facts.var_is_mut_ref_mask & vbit) == 0 {
                        facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                    }
                    if (target_var as usize) < BCK_MAX_VARS {
                        facts.var_is_ref_mask |= 1u64 << target_var;
                        if is_mut {
                            facts.var_is_mut_ref_mask |= 1u64 << target_var;
                        }
                        cpu_add_subset(facts, v, target_var);
                    }
                    if is_ret_expr {
                        cpu_set_ret_var(facts, pt, v);
                    }
                } else {
                    if is_mut {
                        facts.pt_borrow_mut[pt_i] |= vbit;
                    } else {
                        facts.pt_borrow_imm[pt_i] |= vbit;
                    }
                    let is_local = !v_is_param_ref;
                    let lid = cpu_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                    if lid != BCK_INVALID_U32 {
                        facts.pt_loan_issued[pt_i] |= 1u32 << lid;
                        if (target_var as usize) < BCK_MAX_VARS {
                            facts.var_init_loans[target_var as usize] |= 1u32 << lid;
                            facts.var_is_ref_mask |= 1u64 << target_var;
                            if is_mut {
                                facts.var_is_mut_ref_mask |= 1u64 << target_var;
                            }
                        }
                    }
                    if is_ret_expr && is_local {
                        facts.pt_ret_info[pt_i] |= BCK_RET_DIRECT_LOCAL_REF;
                    }
                }
            }
            let mut scan = after_base;
            while scan < e {
                if tokens[scan].kind == TOK_LBRACKET {
                    let idx_end = cpu_skip_balanced(tokens, scan, e, TOK_LBRACKET, TOK_RBRACKET);
                    if idx_end > scan + 1 {
                        for tok in &tokens[(scan + 1)..(idx_end - 1)] {
                            if tok.kind == TOK_IDENT {
                                let iv = cpu_lookup_var(ctx, facts.num_vars, tok.data);
                                if (iv as usize) < BCK_MAX_VARS {
                                    facts.pt_use[pt_i] |= 1u64 << iv;
                                }
                            }
                        }
                    }
                    scan = idx_end;
                    continue;
                }
                scan += 1;
            }
        }
        return;
    }

    // Shape B: bare variable `v`
    if !has_top_binop && e == s + 1 && (tokens[s].kind == TOK_IDENT || cpu_is_self_val(tokens[s])) {
        let h = if cpu_is_self_val(tokens[s]) { BCK_HASH_SELF } else { tokens[s].data };
        let v = cpu_lookup_var(ctx, facts.num_vars, h);
        if (v as usize) < BCK_MAX_VARS {
            let vbit = 1u64 << v;
            facts.pt_use[pt_i] |= vbit;
            if (facts.var_is_move_mask & vbit) != 0 {
                facts.pt_moved[pt_i] |= vbit;
                if is_let_init && (target_var as usize) < BCK_MAX_VARS {
                    facts.var_is_move_mask |= 1u64 << target_var;
                }
            }
            if (facts.var_is_ref_mask & vbit) != 0 {
                if (target_var as usize) < BCK_MAX_VARS {
                    facts.var_is_ref_mask |= 1u64 << target_var;
                    if (facts.var_is_mut_ref_mask & vbit) != 0 {
                        facts.var_is_mut_ref_mask |= 1u64 << target_var;
                    }
                    cpu_add_subset(facts, v, target_var);
                }
                if is_ret_expr {
                    cpu_set_ret_var(facts, pt, v);
                }
            } else if is_ret_expr && (facts.fn_flags & BCK_FN_RETURNS_REF) != 0 {
                cpu_set_ret_var(facts, pt, v);
            }
        }
        return;
    }

    // Shape C: general expression scan
    // Only apply Move/Ref type inference when the constructor/call spans the entire RHS expression
    // (so trailing `.unwrap()`, `.len()`, `.field`, `?`, etc. do not inherit the receiver's type).
    if is_let_init && (target_var as usize) < BCK_MAX_VARS && !has_top_binop {
        let t0 = tokens[s];
        if t0.kind == TOK_IDENT || cpu_is_self_ty(t0) {
            let mut after_t0 = s + 1;
            if after_t0 + 1 < e && tokens[after_t0].kind == TOK_COLON_COLON && tokens[after_t0 + 1].kind == TOK_LT {
                after_t0 = cpu_skip_angles(tokens, after_t0 + 1, e);
            }
            if after_t0 < e && tokens[after_t0].kind == TOK_LBRACE {
                let end_lit = cpu_skip_balanced(tokens, after_t0, e, TOK_LBRACE, TOK_RBRACE);
                if end_lit == e && (cpu_is_self_ty(t0) || !cpu_hashset_contains(cp_hashes, cp_mask, t0.data)) {
                    facts.var_is_move_mask |= 1u64 << target_var;
                }
            } else if s + 1 < e && tokens[s + 1].kind == TOK_COLON_COLON {
                let mut q = s + 1;
                for _ in 0..8 {
                    if q < e && tokens[q].kind == TOK_COLON_COLON {
                        q += 1;
                        if q < e && tokens[q].kind == TOK_LT {
                            q = cpu_skip_angles(tokens, q, e);
                        } else if q < e && tokens[q].kind == TOK_IDENT {
                            q += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if q < e && tokens[q].kind == TOK_LPAREN {
                    q = cpu_skip_balanced(tokens, q, e, TOK_LPAREN, TOK_RPAREN);
                } else if q < e && tokens[q].kind == TOK_LBRACE {
                    q = cpu_skip_balanced(tokens, q, e, TOK_LBRACE, TOK_RBRACE);
                }
                if q == e && (cpu_is_self_ty(t0) || cpu_is_noncopy_type_hash(t0.data, nc_hashes, nc_mask)) {
                    facts.var_is_move_mask |= 1u64 << target_var;
                }
            } else if t0.kind == TOK_IDENT && t0.data == BCK_HASH_VEC_MAC && s + 1 < e && tokens[s + 1].kind == TOK_BANG
            {
                facts.var_is_move_mask |= 1u64 << target_var;
            } else if t0.kind == TOK_IDENT && s + 1 < e && tokens[s + 1].kind == TOK_LPAREN {
                let end_call = cpu_skip_balanced(tokens, s + 1, e, TOK_LPAREN, TOK_RPAREN);
                if end_call == e {
                    let rk = cpu_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, t0.data);
                    if rk == BCK_FNRET_MOVE {
                        facts.var_is_move_mask |= 1u64 << target_var;
                    } else if rk == BCK_FNRET_REF {
                        facts.var_is_ref_mask |= 1u64 << target_var;
                    }
                }
            }
        }
    }

    let mut call_stack = [CpuCallFrame::default(); BCK_MAX_CALL_DEPTH];
    let mut call_sp = 0usize;
    let mut paren_depth = 0u32;
    let mut brace_depth_rel = 0u32;
    let mut struct_brace_mask = 0u64;
    let mut expr_moved_mask = 0u64;
    let mut expect_value = true;
    let mut at_struct_field_pos = false;
    let mut next_is_deref = false;

    let mut p = s;
    while p < e {
        let guard = p;
        let tok = tokens[p];
        let k = tok.kind;

        if k == TOK_RPAREN {
            if call_sp > 0 && call_stack[call_sp - 1].paren_depth == paren_depth {
                call_sp -= 1;
            }
            paren_depth = paren_depth.saturating_sub(1);
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_RBRACE {
            if brace_depth_rel > 0 {
                struct_brace_mask &= !(1u64 << (brace_depth_rel & 63));
                brace_depth_rel -= 1;
            }
            at_struct_field_pos = false;
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_RBRACKET {
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_COMMA {
            expect_value = true;
            next_is_deref = false;
            if brace_depth_rel > 0 && (struct_brace_mask & (1u64 << (brace_depth_rel & 63))) != 0 {
                at_struct_field_pos = true;
            }
            p += 1;
            continue;
        }
        if k == TOK_LPAREN {
            paren_depth += 1;
            expect_value = true;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_LBRACKET {
            expect_value = true;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_LBRACE {
            brace_depth_rel += 1;
            expect_value = true;
            next_is_deref = false;
            p += 1;
            continue;
        }
        if k == TOK_KW_AS {
            p += 1;
            cpu_parse_type_flags(tokens, &mut p, e, nc_hashes, nc_mask);
            expect_value = false;
            next_is_deref = false;
            if p <= guard {
                p = guard + 1;
            }
            continue;
        }
        if at_struct_field_pos && k == TOK_IDENT && p + 1 < e && tokens[p + 1].kind == TOK_COLON {
            at_struct_field_pos = false;
            expect_value = true;
            p += 2;
            continue;
        }
        at_struct_field_pos = false;

        if k == TOK_STAR && expect_value {
            next_is_deref = true;
            expect_value = true;
            p += 1;
            continue;
        }

        if (k == TOK_AMP || k == TOK_AMP_AMP) && expect_value {
            let amp_tok = p as u32;
            p += 1;
            let mut is_mut = false;
            if p < e && tokens[p].kind == TOK_KW_MUT {
                is_mut = true;
                p += 1;
            }
            let mut is_reborrow = false;
            if p < e && tokens[p].kind == TOK_STAR {
                is_reborrow = true;
                p += 1;
            }
            if p < e && (tokens[p].kind == TOK_IDENT || cpu_is_self_val(tokens[p])) {
                let h = if cpu_is_self_val(tokens[p]) { BCK_HASH_SELF } else { tokens[p].data };
                let v = cpu_lookup_var(ctx, facts.num_vars, h);
                p += 1;
                if (v as usize) < BCK_MAX_VARS {
                    let vbit = 1u64 << v;
                    facts.pt_use[pt_i] |= vbit;
                    if !is_reborrow {
                        if is_mut {
                            facts.pt_borrow_mut[pt_i] |= vbit;
                        } else {
                            facts.pt_borrow_imm[pt_i] |= vbit;
                        }
                        if call_sp > 0 {
                            let ci = call_sp - 1;
                            if is_mut {
                                let conflict = (call_stack[ci].arg_mut_mask
                                    | call_stack[ci].arg_imm_mask
                                    | call_stack[ci].arg_use_mask
                                    | call_stack[ci].arg_move_mask)
                                    & vbit;
                                if conflict != 0 {
                                    facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_mut_mask |= vbit;
                            } else {
                                let conflict = (call_stack[ci].arg_mut_mask | call_stack[ci].arg_move_mask) & vbit;
                                if conflict != 0 {
                                    facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                                }
                                call_stack[ci].arg_imm_mask |= vbit;
                            }
                            let prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt as usize) < BCK_MAX_VARS {
                                let is_local = (facts.var_is_param_ref_mask & vbit) == 0;
                                let lid = cpu_alloc_loan(facts, v, is_mut, is_local, amp_tok);
                                if lid != BCK_INVALID_U32 {
                                    facts.pt_loan_issued[pt_i] |= 1u32 << lid;
                                    facts.var_init_loans[prop_tgt as usize] |= 1u32 << lid;
                                    facts.var_is_ref_mask |= 1u64 << prop_tgt;
                                }
                            }
                        }
                    }
                }
                for _ in 0..8 {
                    if p + 1 < e && tokens[p].kind == TOK_DOT && tokens[p + 1].kind == TOK_IDENT {
                        p += 2;
                    } else {
                        break;
                    }
                }
            }
            expect_value = false;
            next_is_deref = false;
            continue;
        }

        if k == TOK_IDENT && p + 1 < e && tokens[p + 1].kind == TOK_BANG {
            let is_borr_mac = cpu_is_borrow_macro_hash(tok.data);
            p += 2;
            if p < e && (tokens[p].kind == TOK_LPAREN || tokens[p].kind == TOK_LBRACKET) {
                if tokens[p].kind == TOK_LPAREN {
                    paren_depth += 1;
                    if call_sp < BCK_MAX_CALL_DEPTH {
                        call_stack[call_sp] = CpuCallFrame {
                            paren_depth,
                            is_borrow_macro: u32::from(is_borr_mac),
                            propagate_ref_target: BCK_NO_VAR,
                            ..Default::default()
                        };
                        call_sp += 1;
                    }
                }
                p += 1;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        if (k == TOK_IDENT || cpu_is_self_ty(tok)) && p + 1 < e && tokens[p + 1].kind == TOK_COLON_COLON {
            let mut last_name = tok.data;
            p += 1;
            for _ in 0..6 {
                if p < e && tokens[p].kind == TOK_COLON_COLON {
                    p += 1;
                    if p < e && tokens[p].kind == TOK_LT {
                        p = cpu_skip_angles(tokens, p, e);
                    } else if p < e && tokens[p].kind == TOK_IDENT {
                        last_name = tokens[p].data;
                        p += 1;
                    }
                } else {
                    break;
                }
            }
            if p < e && tokens[p].kind == TOK_LBRACE {
                brace_depth_rel += 1;
                struct_brace_mask |= 1u64 << (brace_depth_rel & 63);
                at_struct_field_pos = true;
                expect_value = true;
                p += 1;
            } else if p < e && tokens[p].kind == TOK_LPAREN {
                paren_depth += 1;
                if call_sp < BCK_MAX_CALL_DEPTH {
                    let mut prop_tgt = BCK_NO_VAR;
                    if (target_var as usize) < BCK_MAX_VARS && paren_depth == 1 {
                        let tgt_is_ref = (facts.var_is_ref_mask & (1u64 << target_var)) != 0;
                        if tgt_is_ref
                            || cpu_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, last_name) == BCK_FNRET_REF
                        {
                            prop_tgt = target_var;
                        }
                    }
                    call_stack[call_sp] =
                        CpuCallFrame { paren_depth, propagate_ref_target: prop_tgt, ..Default::default() };
                    call_sp += 1;
                }
                expect_value = true;
                p += 1;
            } else {
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        if (k == TOK_IDENT || cpu_is_self_ty(tok)) && p + 1 < e && tokens[p + 1].kind == TOK_LBRACE {
            p += 2;
            brace_depth_rel += 1;
            struct_brace_mask |= 1u64 << (brace_depth_rel & 63);
            at_struct_field_pos = true;
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        if k == TOK_IDENT && p + 1 < e && tokens[p + 1].kind == TOK_LPAREN {
            let fn_hash = tok.data;
            p += 2;
            paren_depth += 1;
            if call_sp < BCK_MAX_CALL_DEPTH {
                let mut prop_tgt = BCK_NO_VAR;
                if (target_var as usize) < BCK_MAX_VARS && paren_depth == 1 {
                    let tgt_is_ref = (facts.var_is_ref_mask & (1u64 << target_var)) != 0;
                    if tgt_is_ref
                        || cpu_hashmap_lookup(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, fn_hash) == BCK_FNRET_REF
                    {
                        prop_tgt = target_var;
                    }
                }
                call_stack[call_sp] = CpuCallFrame {
                    paren_depth,
                    is_borrow_macro: u32::from(fn_hash == BCK_HASH_ERIS_WRITE_I64 || fn_hash == BCK_HASH_ERIS_FMT_PUSH),
                    propagate_ref_target: prop_tgt,
                    ..Default::default()
                };
                call_sp += 1;
            }
            expect_value = true;
            next_is_deref = false;
            continue;
        }

        if k == TOK_IDENT || cpu_is_self_val(tok) {
            let h = if cpu_is_self_val(tok) { BCK_HASH_SELF } else { tok.data };
            let v = cpu_lookup_var(ctx, facts.num_vars, h);
            p += 1;
            let followed_by_dot = p < e && tokens[p].kind == TOK_DOT;
            let followed_by_idx = p < e && tokens[p].kind == TOK_LBRACKET;

            if (v as usize) < BCK_MAX_VARS {
                let vbit = 1u64 << v;
                facts.pt_use[pt_i] |= vbit;

                let is_direct_method = followed_by_dot
                    && p + 2 < e
                    && tokens[p + 1].kind == TOK_IDENT
                    && (tokens[p + 2].kind == TOK_LPAREN || tokens[p + 2].kind == TOK_COLON_COLON);

                if is_direct_method {
                    let mhash = tokens[p + 1].data;
                    let mut recv = cpu_hashmap_lookup(method_hashes, method_kinds, method_mask, mhash);
                    if recv == BCK_RECV_NONE && cpu_is_mutating_std_method(mhash) {
                        recv = BCK_RECV_MUT_REF;
                    }
                    if recv == BCK_RECV_MUT_REF {
                        let v_is_ref = (facts.var_is_ref_mask & vbit) != 0;
                        if v_is_ref {
                            if (facts.var_is_mut_ref_mask & vbit) == 0 {
                                facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                        } else {
                            facts.pt_borrow_mut[pt_i] |= vbit;
                            facts.pt_mutated[pt_i] |= vbit;
                        }
                    } else if recv == BCK_RECV_VALUE {
                        if (facts.var_is_move_mask & vbit) != 0 {
                            if (expr_moved_mask & vbit) != 0 {
                                facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_UAM;
                            }
                            facts.pt_moved[pt_i] |= vbit;
                            expr_moved_mask |= vbit;
                        }
                    } else {
                        facts.pt_borrow_imm[pt_i] |= vbit;
                    }
                    p += 2;
                    if p + 1 < e && tokens[p].kind == TOK_COLON_COLON && tokens[p + 1].kind == TOK_LT {
                        p = cpu_skip_angles(tokens, p + 1, e);
                    }
                    if p < e && tokens[p].kind == TOK_LPAREN {
                        paren_depth += 1;
                        if call_sp < BCK_MAX_CALL_DEPTH {
                            call_stack[call_sp] =
                                CpuCallFrame { paren_depth, propagate_ref_target: BCK_NO_VAR, ..Default::default() };
                            call_sp += 1;
                        }
                        p += 1;
                        expect_value = true;
                        next_is_deref = false;
                        continue;
                    }
                } else if followed_by_dot
                    || followed_by_idx
                    || next_is_deref
                    || (p < e && (tokens[p].kind == TOK_EQ_EQ || tokens[p].kind == TOK_BANG_EQ))
                    || (p >= 2 && (tokens[p - 2].kind == TOK_EQ_EQ || tokens[p - 2].kind == TOK_BANG_EQ))
                {
                    if call_sp > 0 {
                        let ci = call_sp - 1;
                        if (call_stack[ci].arg_mut_mask & vbit) != 0 {
                            facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                    }
                } else {
                    let in_borr_macro = call_sp > 0 && call_stack[call_sp - 1].is_borrow_macro != 0;
                    if (facts.var_is_move_mask & vbit) != 0 && !in_borr_macro {
                        if (expr_moved_mask & vbit) != 0 {
                            facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_UAM;
                        }
                        facts.pt_moved[pt_i] |= vbit;
                        expr_moved_mask |= vbit;
                        if call_sp > 0 {
                            let ci = call_sp - 1;
                            if ((call_stack[ci].arg_imm_mask | call_stack[ci].arg_mut_mask) & vbit) != 0 {
                                facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                            call_stack[ci].arg_move_mask |= vbit;
                        }
                    } else if call_sp > 0 {
                        let ci = call_sp - 1;
                        if (call_stack[ci].arg_mut_mask & vbit) != 0 {
                            facts.pt_ret_info[pt_i] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                        call_stack[ci].arg_use_mask |= vbit;
                        if (facts.var_is_ref_mask & vbit) != 0 {
                            let prop_tgt = call_stack[ci].propagate_ref_target;
                            if (prop_tgt as usize) < BCK_MAX_VARS {
                                cpu_add_subset(facts, v, prop_tgt);
                            }
                        }
                    }
                }
            }

            let mut opened_call = false;
            for _ in 0..8 {
                if p < e && tokens[p].kind == TOK_DOT {
                    if p + 2 < e && tokens[p + 1].kind == TOK_IDENT && tokens[p + 2].kind == TOK_LPAREN {
                        p += 3;
                        paren_depth += 1;
                        if call_sp < BCK_MAX_CALL_DEPTH {
                            call_stack[call_sp] =
                                CpuCallFrame { paren_depth, propagate_ref_target: BCK_NO_VAR, ..Default::default() };
                            call_sp += 1;
                        }
                        opened_call = true;
                        break;
                    } else if p + 1 < e && (tokens[p + 1].kind == TOK_IDENT || tokens[p + 1].kind == TOK_INT) {
                        p += 2;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            expect_value = opened_call;
            next_is_deref = false;
            continue;
        }

        if k == TOK_DOT {
            if p + 1 < e && (tokens[p + 1].kind == TOK_IDENT || tokens[p + 1].kind == TOK_INT) {
                if p + 2 < e && tokens[p + 1].kind == TOK_IDENT && tokens[p + 2].kind == TOK_LPAREN {
                    p += 3;
                    paren_depth += 1;
                    if call_sp < BCK_MAX_CALL_DEPTH {
                        call_stack[call_sp] =
                            CpuCallFrame { paren_depth, propagate_ref_target: BCK_NO_VAR, ..Default::default() };
                        call_sp += 1;
                    }
                    expect_value = true;
                } else {
                    p += 2;
                    expect_value = false;
                }
            } else {
                p += 1;
                expect_value = false;
            }
            next_is_deref = false;
            continue;
        }

        if matches!(
            k,
            TOK_INT
                | TOK_STRING
                | TOK_CHAR
                | TOK_FLOAT
                | TOK_INT_U64
                | TOK_INT_U32
                | TOK_INT_U8
                | TOK_INT_I32
                | TOK_KW_TRUE
                | TOK_KW_FALSE
        ) {
            expect_value = false;
            next_is_deref = false;
            p += 1;
            continue;
        }

        expect_value = true;
        next_is_deref = false;
        p += 1;
        if p <= guard {
            p = guard + 1;
        }
    }
}

fn cpu_find_innermost_loop(ctx: &CpuExtractCtx) -> Option<usize> {
    let mut found = None;
    for i in 0..ctx.ctrl_sp {
        if ctx.ctrl[i].kind == BCK_CTRL_LOOP {
            found = Some(i);
        }
    }
    found
}

#[allow(clippy::too_many_arguments)]
fn cpu_extract_single_fn(
    tokens: &[Token],
    span: BckFnSpan,
    nc_hashes: &[u32],
    nc_mask: u32,
    cp_hashes: &[u32],
    cp_mask: u32,
    method_hashes: &[u32],
    method_kinds: &[u32],
    method_mask: u32,
    fn_ret_hashes: &[u32],
    fn_ret_kinds: &[u32],
    fn_ret_mask: u32,
    facts: &mut BckFnFacts,
) {
    *facts = BckFnFacts::default();
    facts.fn_flags = span.flags;
    facts.early_err_tok = span.start_tok;
    for p in 0..BCK_MAX_POINTS {
        facts.pt_tok[p] = span.start_tok;
    }

    if (span.flags & BCK_FN_SKIPPED) != 0 || span.body_tok == BCK_INVALID_U32 || span.end_tok <= span.body_tok {
        return;
    }

    let mut ctx = CpuExtractCtx::default();

    // Parse parameters into scope 0
    let body_tok = span.body_tok as usize;
    let mut p = span.start_tok as usize + 2;
    if p < body_tok && tokens[p].kind == TOK_LT {
        p = cpu_skip_angles(tokens, p, body_tok);
    }
    if p < body_tok && tokens[p].kind == TOK_LPAREN {
        let rp = cpu_skip_balanced(tokens, p, body_tok, TOK_LPAREN, TOK_RPAREN);
        let mut q = p + 1;
        let param_end = rp.saturating_sub(1);
        for _ in 0..64 {
            if q >= param_end {
                break;
            }
            let q_guard = q;
            if tokens[q].kind == TOK_COMMA {
                q += 1;
                continue;
            }
            if tokens[q].kind == TOK_AMP {
                q += 1;
                if q < param_end && tokens[q].kind == TOK_APOSTROPHE {
                    q += 1;
                    if q < param_end && tokens[q].kind == TOK_IDENT {
                        q += 1;
                    }
                }
                let mut is_mut = false;
                if q < param_end && tokens[q].kind == TOK_KW_MUT {
                    is_mut = true;
                    q += 1;
                }
                if q < param_end && cpu_is_self_val(tokens[q]) {
                    let sv = cpu_declare_var(facts, &mut ctx, BCK_HASH_SELF);
                    if (sv as usize) < BCK_MAX_VARS {
                        let bit = 1u64 << sv;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if is_mut {
                            facts.var_is_mut_ref_mask |= bit;
                        }
                    }
                    q += 1;
                }
                continue;
            }
            if tokens[q].kind == TOK_KW_MUT {
                q += 1;
            }
            if q < param_end && cpu_is_self_val(tokens[q]) {
                let sv = cpu_declare_var(facts, &mut ctx, BCK_HASH_SELF);
                if (sv as usize) < BCK_MAX_VARS {
                    facts.var_is_move_mask |= 1u64 << sv;
                }
                q += 1;
                if q < param_end && tokens[q].kind == TOK_COLON {
                    q += 1;
                    let tf = cpu_parse_type_flags(tokens, &mut q, param_end, nc_hashes, nc_mask);
                    if (sv as usize) < BCK_MAX_VARS && (tf & BCK_TY_IS_REF) != 0 {
                        let bit = 1u64 << sv;
                        facts.var_is_move_mask &= !bit;
                        facts.var_is_ref_mask |= bit;
                        facts.var_is_param_ref_mask |= bit;
                        if (tf & BCK_TY_IS_MUT_REF) != 0 {
                            facts.var_is_mut_ref_mask |= bit;
                        }
                    }
                }
                continue;
            }
            if q < param_end && tokens[q].kind == TOK_IDENT {
                let phash = tokens[q].data;
                let pv = cpu_declare_var(facts, &mut ctx, phash);
                q += 1;
                if q < param_end && tokens[q].kind == TOK_COLON {
                    q += 1;
                    let tf = cpu_parse_type_flags(tokens, &mut q, param_end, nc_hashes, nc_mask);
                    if (pv as usize) < BCK_MAX_VARS {
                        let bit = 1u64 << pv;
                        if (tf & BCK_TY_IS_REF) != 0 {
                            facts.var_is_ref_mask |= bit;
                            facts.var_is_param_ref_mask |= bit;
                            if (tf & BCK_TY_IS_MUT_REF) != 0 {
                                facts.var_is_mut_ref_mask |= bit;
                            }
                        } else if (tf & BCK_TY_IS_MOVE) != 0 {
                            facts.var_is_move_mask |= bit;
                        }
                    }
                }
                continue;
            }
            if q <= q_guard {
                q = q_guard + 1;
            }
        }
    }

    let entry_pt = cpu_alloc_pt(facts, span.body_tok);
    for v in 0..facts.num_vars {
        facts.pt_def[entry_pt as usize] |= 1u64 << v;
        facts.pt_reinit[entry_pt as usize] |= 1u64 << v;
    }
    ctx.cur_pt = entry_pt;
    ctx.scope_depth = 1;
    cpu_push_ctrl(&mut ctx, BCK_CTRL_FN, BCK_NO_PT, BCK_NO_PT, BCK_NO_VAR, 0, 1);

    let mut pos = body_tok + 1;
    let limit = span.end_tok as usize + 1;
    let max_steps = (limit - pos) + 32;

    for _ in 0..max_steps {
        if pos >= limit || ctx.ctrl_sp == 0 {
            break;
        }
        let guard = pos;
        let k = tokens[pos].kind;
        let top = ctx.ctrl[ctx.ctrl_sp - 1];

        if k == TOK_SEMI {
            pos += 1;
            continue;
        }

        if k == TOK_RBRACE {
            pos += 1;
            cpu_pop_scope(&mut ctx, facts.num_vars);
            ctx.ctrl_sp -= 1;

            if top.kind == BCK_CTRL_FN {
                break;
            } else if top.kind == BCK_CTRL_BLOCK {
                // fallthrough stays at ctx.cur_pt
            } else if top.kind == BCK_CTRL_IF_THEN {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if pos < limit && tokens[pos].kind == TOK_KW_ELSE {
                    pos += 1;
                    if pos < limit && tokens[pos].kind == TOK_KW_IF {
                        let if2_tok = pos as u32;
                        pos += 1;
                        let cond_start = pos;
                        let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
                        ctx.cur_pt = top.pt_a;
                        let cond2_pt = cpu_chain_pt(facts, &mut ctx, if2_tok);
                        if cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET {
                            let mut eq_p = cond_start + 1;
                            while eq_p < cond_end && tokens[eq_p].kind != TOK_EQ {
                                eq_p += 1;
                            }
                            if eq_p + 1 < cond_end {
                                cpu_scan_expr(
                                    tokens,
                                    eq_p + 1,
                                    cond_end,
                                    nc_hashes,
                                    nc_mask,
                                    cp_hashes,
                                    cp_mask,
                                    method_hashes,
                                    method_kinds,
                                    method_mask,
                                    fn_ret_hashes,
                                    fn_ret_kinds,
                                    fn_ret_mask,
                                    facts,
                                    &ctx,
                                    cond2_pt,
                                    BCK_NO_VAR,
                                    false,
                                    false,
                                );
                            }
                        } else {
                            cpu_scan_expr(
                                tokens,
                                cond_start,
                                cond_end,
                                nc_hashes,
                                nc_mask,
                                cp_hashes,
                                cp_mask,
                                method_hashes,
                                method_kinds,
                                method_mask,
                                fn_ret_hashes,
                                fn_ret_kinds,
                                fn_ret_mask,
                                facts,
                                &ctx,
                                cond2_pt,
                                BCK_NO_VAR,
                                false,
                                false,
                            );
                        }
                        pos = cond_end;
                        if pos < limit && tokens[pos].kind == TOK_LBRACE {
                            pos += 1;
                            ctx.scope_depth += 1;
                            cpu_push_ctrl(
                                &mut ctx,
                                BCK_CTRL_IF_THEN,
                                cond2_pt,
                                top.pt_b,
                                top.assign_target,
                                top.assign_flags,
                                top.is_tail_ctx,
                            );
                        } else {
                            cpu_add_edge(facts, cond2_pt, top.pt_b);
                            ctx.cur_pt = top.pt_b;
                        }
                    } else if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.cur_pt = top.pt_a;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(
                            &mut ctx,
                            BCK_CTRL_IF_ELSE,
                            top.pt_a,
                            top.pt_b,
                            top.assign_target,
                            top.assign_flags,
                            top.is_tail_ctx,
                        );
                    } else {
                        cpu_add_edge(facts, top.pt_a, top.pt_b);
                        ctx.cur_pt = top.pt_b;
                    }
                } else {
                    cpu_add_edge(facts, top.pt_a, top.pt_b);
                    ctx.cur_pt = top.pt_b;
                }
            } else if top.kind == BCK_CTRL_IF_ELSE {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                ctx.cur_pt = top.pt_b;
            } else if top.kind == BCK_CTRL_LOOP {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_a);
                }
                ctx.cur_pt = top.pt_b;
            } else if top.kind == BCK_CTRL_MATCH_ARM {
                if ctx.cur_pt != BCK_NO_PT {
                    cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                }
                if pos < limit && tokens[pos].kind == TOK_COMMA {
                    pos += 1;
                }
                ctx.cur_pt = top.pt_a;
            } else if top.kind == BCK_CTRL_MATCH {
                ctx.cur_pt = top.pt_b;
            }
            continue;
        }

        if top.kind == BCK_CTRL_MATCH {
            ctx.cur_pt = top.pt_a;
            let pat_start = pos;
            let mut arrow_pos = pos;
            let mut pd = 0u32;
            while arrow_pos < limit {
                let ak = tokens[arrow_pos].kind;
                if ak == TOK_LPAREN {
                    pd += 1;
                } else if ak == TOK_RPAREN {
                    pd = pd.saturating_sub(1);
                } else if (ak == TOK_FAT_ARROW || ak == TOK_RBRACE) && pd == 0 {
                    break;
                }
                arrow_pos += 1;
            }
            if arrow_pos >= limit || tokens[arrow_pos].kind != TOK_FAT_ARROW {
                pos = if arrow_pos > guard { arrow_pos } else { guard + 1 };
                continue;
            }
            ctx.scope_depth += 1;
            let arm_bind_pt = cpu_chain_pt(facts, &mut ctx, pat_start as u32);
            let mut in_pat_parens = false;
            for tok in &tokens[pat_start..arrow_pos] {
                if tok.kind == TOK_LPAREN {
                    in_pat_parens = true;
                } else if tok.kind == TOK_RPAREN {
                    in_pat_parens = false;
                } else if in_pat_parens && tok.kind == TOK_IDENT {
                    let bv = cpu_declare_var(facts, &mut ctx, tok.data);
                    if (bv as usize) < BCK_MAX_VARS && arm_bind_pt != BCK_NO_PT {
                        facts.pt_def[arm_bind_pt as usize] |= 1u64 << bv;
                        facts.pt_reinit[arm_bind_pt as usize] |= 1u64 << bv;
                    }
                }
            }
            pos = arrow_pos + 1;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                cpu_push_ctrl(
                    &mut ctx,
                    BCK_CTRL_MATCH_ARM,
                    top.pt_a,
                    top.pt_b,
                    top.assign_target,
                    top.assign_flags,
                    top.is_tail_ctx,
                );
            } else {
                let arm_start = pos;
                let mut arm_end = pos;
                let (mut apd, mut abd, mut acd) = (0u32, 0u32, 0u32);
                while arm_end < limit {
                    let ak = tokens[arm_end].kind;
                    if ak == TOK_LPAREN {
                        apd += 1;
                    } else if ak == TOK_RPAREN {
                        apd = apd.saturating_sub(1);
                    } else if ak == TOK_LBRACKET {
                        abd += 1;
                    } else if ak == TOK_RBRACKET {
                        abd = abd.saturating_sub(1);
                    } else if ak == TOK_LBRACE {
                        acd += 1;
                    } else if ak == TOK_RBRACE {
                        if acd == 0 && apd == 0 && abd == 0 {
                            break;
                        }
                        acd = acd.saturating_sub(1);
                    } else if ak == TOK_COMMA && apd == 0 && abd == 0 && acd == 0 {
                        break;
                    }
                    arm_end += 1;
                }
                if arm_start < arm_end {
                    if tokens[arm_start].kind == TOK_KW_RETURN {
                        let rpt = cpu_chain_pt(facts, &mut ctx, arm_start as u32);
                        if arm_start + 1 < arm_end {
                            cpu_scan_expr(
                                tokens,
                                arm_start + 1,
                                arm_end,
                                nc_hashes,
                                nc_mask,
                                cp_hashes,
                                cp_mask,
                                method_hashes,
                                method_kinds,
                                method_mask,
                                fn_ret_hashes,
                                fn_ret_kinds,
                                fn_ret_mask,
                                facts,
                                &ctx,
                                rpt,
                                BCK_NO_VAR,
                                false,
                                true,
                            );
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if tokens[arm_start].kind == TOK_KW_BREAK {
                        if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                            && ctx.cur_pt != BCK_NO_PT
                        {
                            cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else if tokens[arm_start].kind == TOK_KW_CONTINUE {
                        if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                            && ctx.cur_pt != BCK_NO_PT
                        {
                            cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
                        }
                        ctx.cur_pt = BCK_NO_PT;
                    } else {
                        let apt = cpu_chain_pt(facts, &mut ctx, arm_start as u32);
                        let arm_ret = top.is_tail_ctx != 0;
                        let arm_let = (top.assign_flags & 1) != 0;
                        cpu_scan_expr(
                            tokens,
                            arm_start,
                            arm_end,
                            nc_hashes,
                            nc_mask,
                            cp_hashes,
                            cp_mask,
                            method_hashes,
                            method_kinds,
                            method_mask,
                            fn_ret_hashes,
                            fn_ret_kinds,
                            fn_ret_mask,
                            facts,
                            &ctx,
                            apt,
                            top.assign_target,
                            arm_let,
                            arm_ret,
                        );
                        if (top.assign_target as usize) < BCK_MAX_VARS && apt != BCK_NO_PT {
                            let tbit = 1u64 << top.assign_target;
                            facts.pt_def[apt as usize] |= tbit;
                            facts.pt_reinit[apt as usize] |= tbit;
                            if (top.assign_flags & 2) != 0 {
                                facts.pt_mutated[apt as usize] |= tbit;
                            }
                        }
                        if ctx.cur_pt != BCK_NO_PT {
                            cpu_add_edge(facts, ctx.cur_pt, top.pt_b);
                        }
                    }
                }
                cpu_pop_scope(&mut ctx, facts.num_vars);
                pos = arm_end;
                if pos < limit && tokens[pos].kind == TOK_COMMA {
                    pos += 1;
                }
                ctx.cur_pt = top.pt_a;
            }
            continue;
        }

        if matches!(
            k,
            TOK_KW_FN
                | TOK_KW_STRUCT
                | TOK_KW_ENUM
                | TOK_KW_CONST
                | TOK_KW_TYPE
                | TOK_KW_USE
                | TOK_KW_MOD
                | TOK_KW_TRAIT
                | TOK_KW_IMPL
                | TOK_KW_PUB
        ) {
            while pos < limit {
                let skk = tokens[pos].kind;
                if skk == TOK_SEMI {
                    pos += 1;
                    break;
                }
                if skk == TOK_LBRACE {
                    pos = cpu_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                    break;
                }
                pos += 1;
            }
            continue;
        }

        if k == TOK_APOSTROPHE
            && pos + 2 < limit
            && tokens[pos + 1].kind == TOK_IDENT
            && tokens[pos + 2].kind == TOK_COLON
        {
            pos += 3;
            continue;
        }

        if k == TOK_LBRACE {
            let blk_end = cpu_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
            let is_end_tail = blk_end < limit && tokens[blk_end].kind == TOK_RBRACE;
            let child_tail = u32::from(top.is_tail_ctx != 0 && is_end_tail);
            let child_tgt = if is_end_tail { top.assign_target } else { BCK_NO_VAR };
            let child_af = if is_end_tail { top.assign_flags } else { 0 };
            pos += 1;
            ctx.scope_depth += 1;
            cpu_push_ctrl(&mut ctx, BCK_CTRL_BLOCK, BCK_NO_PT, BCK_NO_PT, child_tgt, child_af, child_tail);
            continue;
        }

        if k == TOK_KW_IF {
            let if_tok = pos;
            let child_tail =
                u32::from(top.is_tail_ctx != 0 && cpu_is_tail_after_if(tokens, if_tok, limit, nc_hashes, nc_mask));
            let child_tgt = if child_tail != 0 { top.assign_target } else { BCK_NO_VAR };
            let child_af = if child_tail != 0 { top.assign_flags } else { 0 };
            pos += 1;
            let cond_start = pos;
            let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
            let cond_pt = cpu_chain_pt(facts, &mut ctx, if_tok as u32);
            let join_pt = cpu_alloc_pt(facts, cond_end as u32);

            let mut pat_bind_v = BCK_NO_VAR;
            if cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET {
                let mut eq_p = cond_start + 1;
                while eq_p < cond_end && tokens[eq_p].kind != TOK_EQ {
                    eq_p += 1;
                }
                if eq_p + 1 < cond_end {
                    cpu_scan_expr(
                        tokens,
                        eq_p + 1,
                        cond_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        cond_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                }
                for pp in (cond_start + 1)..eq_p {
                    if tokens[pp].kind == TOK_LPAREN && pp + 1 < eq_p && tokens[pp + 1].kind == TOK_IDENT {
                        pat_bind_v = tokens[pp + 1].data;
                        break;
                    }
                }
            } else {
                cpu_scan_expr(
                    tokens,
                    cond_start,
                    cond_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    cond_pt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
            }
            pos = cond_end;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                if pat_bind_v != BCK_NO_VAR {
                    let bv = cpu_declare_var(facts, &mut ctx, pat_bind_v);
                    if (bv as usize) < BCK_MAX_VARS {
                        let bp = cpu_chain_pt(facts, &mut ctx, cond_start as u32);
                        if bp != BCK_NO_PT {
                            facts.pt_def[bp as usize] |= 1u64 << bv;
                            facts.pt_reinit[bp as usize] |= 1u64 << bv;
                        }
                    }
                }
                cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                cpu_add_edge(facts, cond_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        if k == TOK_KW_WHILE {
            let wh_tok = pos as u32;
            pos += 1;
            let cond_start = pos;
            let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
            let hdr_pt = cpu_chain_pt(facts, &mut ctx, wh_tok);
            let exit_pt = cpu_alloc_pt(facts, cond_end as u32);
            if cond_start < cond_end && tokens[cond_start].kind == TOK_KW_LET {
                let mut eq_p = cond_start + 1;
                while eq_p < cond_end && tokens[eq_p].kind != TOK_EQ {
                    eq_p += 1;
                }
                if eq_p + 1 < cond_end {
                    cpu_scan_expr(
                        tokens,
                        eq_p + 1,
                        cond_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        hdr_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                }
            } else {
                cpu_scan_expr(
                    tokens,
                    cond_start,
                    cond_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    hdr_pt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
            }
            cpu_add_edge(facts, hdr_pt, exit_pt);
            pos = cond_end;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        if k == TOK_KW_LOOP {
            let lp_tok = pos as u32;
            pos += 1;
            let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_tok);
            let exit_pt = cpu_alloc_pt(facts, lp_tok);
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        if k == TOK_KW_FOR {
            let for_tok = pos as u32;
            pos += 1;
            let mut var_hash = 0u32;
            let mut var_hash2 = 0u32;
            if pos < limit && tokens[pos].kind == TOK_LPAREN {
                let rp = cpu_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
                for tok in &tokens[(pos + 1)..rp] {
                    if tok.kind == TOK_IDENT {
                        if var_hash == 0 {
                            var_hash = tok.data;
                        } else if var_hash2 == 0 {
                            var_hash2 = tok.data;
                        }
                    }
                }
                pos = rp;
            } else {
                if pos < limit && tokens[pos].kind == TOK_AMP {
                    pos += 1;
                    if pos < limit && tokens[pos].kind == TOK_KW_MUT {
                        pos += 1;
                    }
                } else if pos < limit && tokens[pos].kind == TOK_KW_MUT {
                    pos += 1;
                }
                if pos < limit && tokens[pos].kind == TOK_IDENT {
                    var_hash = tokens[pos].data;
                    pos += 1;
                } else if pos < limit && tokens[pos].kind == TOK_UNDERSCORE {
                    pos += 1;
                }
            }
            if pos < limit && tokens[pos].kind == TOK_KW_IN {
                pos += 1;
            }
            let iter_start = pos;
            let iter_end = cpu_find_cond_end(tokens, iter_start, limit, nc_hashes, nc_mask);
            let iter_pt = cpu_chain_pt(facts, &mut ctx, for_tok);
            let mut iter_ref_var = BCK_NO_VAR;
            if iter_start < iter_end && tokens[iter_start].kind == TOK_AMP {
                iter_ref_var = cpu_declare_var(facts, &mut ctx, 0x1000_0000 ^ for_tok);
                if (iter_ref_var as usize) < BCK_MAX_VARS && iter_pt != BCK_NO_PT {
                    facts.pt_def[iter_pt as usize] |= 1u64 << iter_ref_var;
                    facts.pt_reinit[iter_pt as usize] |= 1u64 << iter_ref_var;
                }
            } else if iter_start + 2 < iter_end
                && tokens[iter_start].kind == TOK_IDENT
                && tokens[iter_start + 1].kind == TOK_DOT
                && tokens[iter_start + 2].kind == TOK_IDENT
            {
                let mh = tokens[iter_start + 2].data;
                let is_mut_iter = mh == BCK_HASH_ITER_MUT || mh == BCK_HASH_CHUNKS_MUT;
                let is_imm_iter = mh == BCK_HASH_ITER
                    || mh == BCK_HASH_BYTES
                    || mh == BCK_HASH_CHARS
                    || mh == BCK_HASH_LINES
                    || mh == BCK_HASH_SPLIT_WHITESPACE
                    || mh == BCK_HASH_SPLIT
                    || mh == BCK_HASH_WINDOWS
                    || mh == BCK_HASH_CHUNKS;
                if (is_mut_iter || is_imm_iter) && iter_pt != BCK_NO_PT {
                    let col_var = cpu_lookup_var(&ctx, facts.num_vars, tokens[iter_start].data);
                    if (col_var as usize) < BCK_MAX_VARS {
                        iter_ref_var = cpu_declare_var(facts, &mut ctx, 0x1000_0000 ^ for_tok);
                        if (iter_ref_var as usize) < BCK_MAX_VARS {
                            facts.pt_def[iter_pt as usize] |= 1u64 << iter_ref_var;
                            facts.pt_reinit[iter_pt as usize] |= 1u64 << iter_ref_var;
                            let vbit = 1u64 << col_var;
                            if is_mut_iter {
                                facts.pt_borrow_mut[iter_pt as usize] |= vbit;
                            } else {
                                facts.pt_borrow_imm[iter_pt as usize] |= vbit;
                            }
                            let is_local = (facts.var_is_param_ref_mask & vbit) == 0;
                            let lid = cpu_alloc_loan(facts, col_var, is_mut_iter, is_local, iter_start as u32);
                            if lid != BCK_INVALID_U32 {
                                facts.pt_loan_issued[iter_pt as usize] |= 1u32 << lid;
                                facts.var_init_loans[iter_ref_var as usize] |= 1u32 << lid;
                                facts.var_is_ref_mask |= 1u64 << iter_ref_var;
                                if is_mut_iter {
                                    facts.var_is_mut_ref_mask |= 1u64 << iter_ref_var;
                                }
                            }
                        }
                    }
                }
            }
            cpu_scan_expr(
                tokens,
                iter_start,
                iter_end,
                nc_hashes,
                nc_mask,
                cp_hashes,
                cp_mask,
                method_hashes,
                method_kinds,
                method_mask,
                fn_ret_hashes,
                fn_ret_kinds,
                fn_ret_mask,
                facts,
                &ctx,
                iter_pt,
                iter_ref_var,
                true,
                false,
            );
            let hdr_pt = cpu_chain_pt(facts, &mut ctx, for_tok);
            let exit_pt = cpu_alloc_pt(facts, iter_end as u32);
            if (iter_ref_var as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                facts.pt_use[hdr_pt as usize] |= 1u64 << iter_ref_var;
            }
            cpu_add_edge(facts, hdr_pt, exit_pt);
            pos = iter_end;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                pos += 1;
                ctx.scope_depth += 1;
                if var_hash != 0 {
                    let lv = cpu_declare_var(facts, &mut ctx, var_hash);
                    if (lv as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                        facts.pt_def[hdr_pt as usize] |= 1u64 << lv;
                        facts.pt_reinit[hdr_pt as usize] |= 1u64 << lv;
                    }
                }
                if var_hash2 != 0 {
                    let lv2 = cpu_declare_var(facts, &mut ctx, var_hash2);
                    if (lv2 as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                        facts.pt_def[hdr_pt as usize] |= 1u64 << lv2;
                        facts.pt_reinit[hdr_pt as usize] |= 1u64 << lv2;
                    }
                }
                cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
            } else {
                ctx.cur_pt = exit_pt;
            }
            continue;
        }

        if k == TOK_KW_MATCH {
            let mt_tok = pos as u32;
            pos += 1;
            let sc_start = pos;
            let sc_end = cpu_find_cond_end(tokens, sc_start, limit, nc_hashes, nc_mask);
            let scrut_pt = cpu_chain_pt(facts, &mut ctx, mt_tok);
            let join_pt = cpu_alloc_pt(facts, sc_end as u32);
            cpu_scan_expr(
                tokens,
                sc_start,
                sc_end,
                nc_hashes,
                nc_mask,
                cp_hashes,
                cp_mask,
                method_hashes,
                method_kinds,
                method_mask,
                fn_ret_hashes,
                fn_ret_kinds,
                fn_ret_mask,
                facts,
                &ctx,
                scrut_pt,
                BCK_NO_VAR,
                false,
                false,
            );
            pos = sc_end;
            if pos < limit && tokens[pos].kind == TOK_LBRACE {
                let m_close = cpu_skip_balanced(tokens, pos, limit, TOK_LBRACE, TOK_RBRACE);
                let is_end_tail = m_close < limit && tokens[m_close].kind == TOK_RBRACE;
                let child_tail = u32::from(top.is_tail_ctx != 0 && is_end_tail);
                let child_tgt = if child_tail != 0 { top.assign_target } else { BCK_NO_VAR };
                let child_af = if child_tail != 0 { top.assign_flags } else { 0 };
                pos += 1;
                ctx.scope_depth += 1;
                cpu_push_ctrl(&mut ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, child_tgt, child_af, child_tail);
            } else {
                cpu_add_edge(facts, scrut_pt, join_pt);
                ctx.cur_pt = join_pt;
            }
            continue;
        }

        if k == TOK_KW_BREAK {
            let brk_tok = pos as u32;
            pos += 1;
            if pos + 1 < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1].kind == TOK_IDENT {
                pos += 2;
            }
            let end_s = cpu_find_stmt_end(tokens, pos, limit);
            if pos < end_s {
                let bpt = cpu_chain_pt(facts, &mut ctx, brk_tok);
                cpu_scan_expr(
                    tokens,
                    pos,
                    end_s,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    bpt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
            }
            if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                && ctx.cur_pt != BCK_NO_PT
            {
                cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_b);
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            continue;
        }

        if k == TOK_KW_CONTINUE {
            pos += 1;
            if pos + 1 < limit && tokens[pos].kind == TOK_APOSTROPHE && tokens[pos + 1].kind == TOK_IDENT {
                pos += 2;
            }
            if let Some(lidx) = cpu_find_innermost_loop(&ctx)
                && ctx.cur_pt != BCK_NO_PT
            {
                cpu_add_edge(facts, ctx.cur_pt, ctx.ctrl[lidx].pt_a);
            }
            ctx.cur_pt = BCK_NO_PT;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            continue;
        }

        if k == TOK_KW_RETURN {
            let ret_tok = pos as u32;
            pos += 1;
            if pos + 2 < limit
                && tokens[pos].kind == TOK_APOSTROPHE
                && tokens[pos + 1].kind == TOK_IDENT
                && tokens[pos + 2].kind == TOK_COLON
            {
                pos += 3;
            }
            if pos < limit && tokens[pos].kind == TOK_KW_LOOP {
                let lp_tok = pos as u32;
                pos += 1;
                let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_tok);
                let exit_pt = cpu_alloc_pt(facts, lp_tok);
                if pos < limit && tokens[pos].kind == TOK_LBRACE {
                    pos += 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, BCK_NO_VAR, 0, 0);
                } else {
                    ctx.cur_pt = exit_pt;
                }
                continue;
            }
            if pos < limit && tokens[pos].kind == TOK_KW_IF {
                let if_tok = pos as u32;
                pos += 1;
                let cond_start = pos;
                let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
                let cond_pt = cpu_chain_pt(facts, &mut ctx, if_tok);
                let join_pt = cpu_alloc_pt(facts, cond_end as u32);
                cpu_scan_expr(
                    tokens,
                    cond_start,
                    cond_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    cond_pt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
                pos = cond_end;
                if pos < limit && tokens[pos].kind == TOK_LBRACE {
                    pos += 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, BCK_NO_VAR, 4, 1);
                }
                continue;
            }
            let end_s = cpu_find_stmt_end(tokens, pos, limit);
            let rpt = cpu_chain_pt(facts, &mut ctx, ret_tok);
            if pos < end_s {
                cpu_scan_expr(
                    tokens,
                    pos,
                    end_s,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    rpt,
                    BCK_NO_VAR,
                    false,
                    true,
                );
            }
            ctx.cur_pt = BCK_NO_PT;
            pos = end_s;
            if pos < limit && tokens[pos].kind == TOK_SEMI {
                pos += 1;
            }
            continue;
        }

        if k == TOK_KW_LET {
            let let_tok = pos as u32;
            pos += 1;
            if pos < limit && tokens[pos].kind == TOK_KW_MUT {
                pos += 1;
            }
            let mut var_id = BCK_NO_VAR;
            let mut var_hash = 0u32;
            let mut is_wildcard = false;
            if pos < limit
                && (tokens[pos].kind == TOK_IDENT || cpu_is_self_ty(tokens[pos]))
                && pos + 1 < limit
                && (tokens[pos + 1].kind == TOK_LBRACE || tokens[pos + 1].kind == TOK_LPAREN)
            {
                let is_braced = tokens[pos + 1].kind == TOK_LBRACE;
                let close_tok = cpu_skip_balanced(
                    tokens,
                    pos + 1,
                    limit,
                    if is_braced { TOK_LBRACE } else { TOK_LPAREN },
                    if is_braced { TOK_RBRACE } else { TOK_RPAREN },
                );
                let tp = cpu_chain_pt(facts, &mut ctx, let_tok);
                for q in (pos + 2)..close_tok {
                    if tokens[q].kind == TOK_IDENT {
                        if is_braced && q + 1 < close_tok && tokens[q + 1].kind == TOK_COLON {
                            continue;
                        }
                        let tv = cpu_declare_var(facts, &mut ctx, tokens[q].data);
                        if (tv as usize) < BCK_MAX_VARS && tp != BCK_NO_PT {
                            facts.pt_def[tp as usize] |= 1u64 << tv;
                            facts.pt_reinit[tp as usize] |= 1u64 << tv;
                        }
                    }
                }
                pos = close_tok;
                is_wildcard = true;
            } else if pos < limit && tokens[pos].kind == TOK_IDENT {
                var_hash = tokens[pos].data;
                pos += 1;
            } else if pos < limit && tokens[pos].kind == TOK_UNDERSCORE {
                is_wildcard = true;
                pos += 1;
            } else if pos < limit && tokens[pos].kind == TOK_LPAREN {
                let rp = cpu_skip_balanced(tokens, pos, limit, TOK_LPAREN, TOK_RPAREN);
                let tp = cpu_chain_pt(facts, &mut ctx, let_tok);
                for tok in &tokens[(pos + 1)..rp] {
                    if tok.kind == TOK_IDENT {
                        let tv = cpu_declare_var(facts, &mut ctx, tok.data);
                        if (tv as usize) < BCK_MAX_VARS && tp != BCK_NO_PT {
                            facts.pt_def[tp as usize] |= 1u64 << tv;
                            facts.pt_reinit[tp as usize] |= 1u64 << tv;
                        }
                    }
                }
                pos = rp;
                is_wildcard = true;
            }

            let mut ty_flags = 0u32;
            if pos < limit && tokens[pos].kind == TOK_COLON {
                pos += 1;
                ty_flags = cpu_parse_type_flags(tokens, &mut pos, limit, nc_hashes, nc_mask);
            }

            if pos < limit && tokens[pos].kind == TOK_EQ {
                pos += 1;
                if pos + 2 < limit
                    && tokens[pos].kind == TOK_APOSTROPHE
                    && tokens[pos + 1].kind == TOK_IDENT
                    && tokens[pos + 2].kind == TOK_COLON
                {
                    pos += 3;
                }
                if pos < limit && tokens[pos].kind == TOK_KW_LOOP {
                    if !is_wildcard && var_hash != 0 {
                        var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                        if (var_id as usize) < BCK_MAX_VARS {
                            let vbit = 1u64 << var_id;
                            if (ty_flags & BCK_TY_IS_REF) != 0 {
                                facts.var_is_ref_mask |= vbit;
                                if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                    facts.var_is_mut_ref_mask |= vbit;
                                }
                            } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                                facts.var_is_move_mask |= vbit;
                            }
                        }
                    }
                    let lp_tok = pos as u32;
                    pos += 1;
                    let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_tok);
                    let exit_pt = cpu_alloc_pt(facts, lp_tok);
                    if (var_id as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                        facts.pt_def[hdr_pt as usize] |= 1u64 << var_id;
                        facts.pt_reinit[hdr_pt as usize] |= 1u64 << var_id;
                    }
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, var_id, 0, 0);
                    } else {
                        ctx.cur_pt = exit_pt;
                    }
                    continue;
                }
                if pos < limit && tokens[pos].kind == TOK_KW_IF {
                    if !is_wildcard && var_hash != 0 {
                        var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                        if (var_id as usize) < BCK_MAX_VARS {
                            let vbit = 1u64 << var_id;
                            if (ty_flags & BCK_TY_IS_REF) != 0 {
                                facts.var_is_ref_mask |= vbit;
                                if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                    facts.var_is_mut_ref_mask |= vbit;
                                }
                            } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                                facts.var_is_move_mask |= vbit;
                            }
                        }
                    }
                    let if_tok = pos as u32;
                    pos += 1;
                    let cond_start = pos;
                    let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
                    let cond_pt = cpu_chain_pt(facts, &mut ctx, if_tok);
                    let join_pt = cpu_alloc_pt(facts, cond_end as u32);
                    cpu_scan_expr(
                        tokens,
                        cond_start,
                        cond_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        cond_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                    pos = cond_end;
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, var_id, 1, 0);
                    } else {
                        cpu_add_edge(facts, cond_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }
                if pos < limit && tokens[pos].kind == TOK_KW_MATCH {
                    if !is_wildcard && var_hash != 0 {
                        var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                        if (var_id as usize) < BCK_MAX_VARS {
                            let vbit = 1u64 << var_id;
                            if (ty_flags & BCK_TY_IS_REF) != 0 {
                                facts.var_is_ref_mask |= vbit;
                                if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                    facts.var_is_mut_ref_mask |= vbit;
                                }
                            } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                                facts.var_is_move_mask |= vbit;
                            }
                        }
                    }
                    let mt_tok = pos as u32;
                    pos += 1;
                    let sc_start = pos;
                    let sc_end = cpu_find_cond_end(tokens, sc_start, limit, nc_hashes, nc_mask);
                    let scrut_pt = cpu_chain_pt(facts, &mut ctx, mt_tok);
                    let join_pt = cpu_alloc_pt(facts, sc_end as u32);
                    cpu_scan_expr(
                        tokens,
                        sc_start,
                        sc_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        scrut_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                    pos = sc_end;
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, var_id, 1, 0);
                    } else {
                        cpu_add_edge(facts, scrut_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }

                let rhs_start = pos;
                let rhs_end = cpu_find_stmt_end(tokens, rhs_start, limit);
                let lpt = cpu_chain_pt(facts, &mut ctx, let_tok);
                let mut new_v = BCK_NO_VAR;
                if !is_wildcard && var_hash != 0 {
                    if (facts.num_vars as usize) < BCK_MAX_VARS {
                        new_v = facts.num_vars;
                        facts.num_vars += 1;
                        ctx.var_hashes[new_v as usize] = var_hash;
                        ctx.var_scopes[new_v as usize] = ctx.scope_depth;
                    } else {
                        new_v = cpu_lookup_var(&ctx, BCK_MAX_VARS as u32, var_hash);
                    }
                    if (new_v as usize) < BCK_MAX_VARS {
                        let vbit = 1u64 << new_v;
                        if (ty_flags & BCK_TY_IS_REF) != 0 {
                            facts.var_is_ref_mask |= vbit;
                            if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                facts.var_is_mut_ref_mask |= vbit;
                            }
                        } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                            facts.var_is_move_mask |= vbit;
                        }
                    }
                }

                cpu_scan_expr(
                    tokens,
                    rhs_start,
                    rhs_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    lpt,
                    new_v,
                    true,
                    false,
                );

                if (new_v as usize) < BCK_MAX_VARS {
                    ctx.var_active_mask |= 1u64 << new_v;
                    if lpt != BCK_NO_PT {
                        facts.pt_def[lpt as usize] |= 1u64 << new_v;
                        facts.pt_reinit[lpt as usize] |= 1u64 << new_v;
                    }
                }
                pos = rhs_end;
                if pos < limit && tokens[pos].kind == TOK_SEMI {
                    pos += 1;
                }
                continue;
            } else {
                let end_s = cpu_find_stmt_end(tokens, pos, limit);
                if !is_wildcard && var_hash != 0 {
                    var_id = cpu_declare_var(facts, &mut ctx, var_hash);
                    if (var_id as usize) < BCK_MAX_VARS {
                        let vbit = 1u64 << var_id;
                        if (ty_flags & BCK_TY_IS_REF) != 0 {
                            facts.var_is_ref_mask |= vbit;
                            if (ty_flags & BCK_TY_IS_MUT_REF) != 0 {
                                facts.var_is_mut_ref_mask |= vbit;
                            }
                        } else if (ty_flags & BCK_TY_IS_MOVE) != 0 {
                            facts.var_is_move_mask |= vbit;
                        }
                    }
                }
                pos = end_s;
                if pos < limit && tokens[pos].kind == TOK_SEMI {
                    pos += 1;
                }
                continue;
            }
        }

        // Assignment or expression / tail statement
        let stmt_start = pos;
        let stmt_end = cpu_find_stmt_end(tokens, stmt_start, limit);
        let has_semi = stmt_end < limit && tokens[stmt_end].kind == TOK_SEMI;
        let is_block_tail = !has_semi && stmt_end < limit && tokens[stmt_end].kind == TOK_RBRACE;

        let mut eq_pos = None;
        {
            let (mut pd, mut bd, mut cd) = (0u32, 0u32, 0u32);
            for q in stmt_start..stmt_end {
                let qk = tokens[q].kind;
                if qk == TOK_LPAREN {
                    pd += 1;
                } else if qk == TOK_RPAREN {
                    pd = pd.saturating_sub(1);
                } else if qk == TOK_LBRACKET {
                    bd += 1;
                } else if qk == TOK_RBRACKET {
                    bd = bd.saturating_sub(1);
                } else if qk == TOK_LBRACE {
                    cd += 1;
                } else if qk == TOK_RBRACE {
                    cd = cd.saturating_sub(1);
                } else if pd == 0 && bd == 0 && cd == 0 && cpu_is_assign_op(qk) {
                    eq_pos = Some(q);
                    break;
                }
            }
        }

        if let Some(ep) = eq_pos {
            let op = tokens[ep].kind;
            let rhs_start = ep + 1;
            let rhs_end = stmt_end;

            if tokens[stmt_start].kind == TOK_STAR {
                let apt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                cpu_scan_expr(
                    tokens,
                    rhs_start,
                    rhs_end,
                    nc_hashes,
                    nc_mask,
                    cp_hashes,
                    cp_mask,
                    method_hashes,
                    method_kinds,
                    method_mask,
                    fn_ret_hashes,
                    fn_ret_kinds,
                    fn_ret_mask,
                    facts,
                    &ctx,
                    apt,
                    BCK_NO_VAR,
                    false,
                    false,
                );
                let mut rp = stmt_start + 1;
                if rp < ep && tokens[rp].kind == TOK_LPAREN {
                    rp += 1;
                }
                if rp < ep && (tokens[rp].kind == TOK_IDENT || cpu_is_self_val(tokens[rp])) {
                    let rh = if cpu_is_self_val(tokens[rp]) { BCK_HASH_SELF } else { tokens[rp].data };
                    let rv = cpu_lookup_var(&ctx, facts.num_vars, rh);
                    if (rv as usize) < BCK_MAX_VARS && apt != BCK_NO_PT {
                        let rbit = 1u64 << rv;
                        facts.pt_use[apt as usize] |= rbit;
                        if (facts.var_is_ref_mask & rbit) != 0 && (facts.var_is_mut_ref_mask & rbit) == 0 {
                            facts.pt_ret_info[apt as usize] |= BCK_RET_IMMEDIATE_CONFLICT;
                        }
                    }
                }
            } else if ep == stmt_start + 1
                && (tokens[stmt_start].kind == TOK_IDENT || cpu_is_self_val(tokens[stmt_start]))
            {
                let lh = if cpu_is_self_val(tokens[stmt_start]) { BCK_HASH_SELF } else { tokens[stmt_start].data };
                let lv = cpu_lookup_var(&ctx, facts.num_vars, lh);
                let rhs_is_ref_rebind = op == TOK_EQ
                    && rhs_start < rhs_end
                    && (tokens[rhs_start].kind == TOK_AMP
                        || tokens[rhs_start].kind == TOK_AMP_AMP
                        || ((lv as usize) < BCK_MAX_VARS && (facts.var_is_ref_mask & (1u64 << lv)) != 0));

                if op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_IF {
                    pos = rhs_start + 1;
                    let cond_start = pos;
                    let cond_end = cpu_find_cond_end(tokens, cond_start, limit, nc_hashes, nc_mask);
                    let cond_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    let join_pt = cpu_alloc_pt(facts, cond_end as u32);
                    cpu_scan_expr(
                        tokens,
                        cond_start,
                        cond_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        cond_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                    pos = cond_end;
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_IF_THEN, cond_pt, join_pt, lv, 2, 0);
                    } else {
                        cpu_add_edge(facts, cond_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }
                if op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_KW_MATCH {
                    pos = rhs_start + 1;
                    let sc_start = pos;
                    let sc_end = cpu_find_cond_end(tokens, sc_start, limit, nc_hashes, nc_mask);
                    let scrut_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    let join_pt = cpu_alloc_pt(facts, sc_end as u32);
                    cpu_scan_expr(
                        tokens,
                        sc_start,
                        sc_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        scrut_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                    if (lv as usize) < BCK_MAX_VARS && scrut_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[scrut_pt as usize] |= lbit;
                        facts.pt_def[scrut_pt as usize] |= lbit;
                        facts.pt_reinit[scrut_pt as usize] |= lbit;
                    }
                    pos = sc_end;
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_MATCH, scrut_pt, join_pt, lv, 2, 0);
                    } else {
                        cpu_add_edge(facts, scrut_pt, join_pt);
                        ctx.cur_pt = join_pt;
                    }
                    continue;
                }
                let assign_lbl_loop = op == TOK_EQ
                    && rhs_start + 3 < rhs_end
                    && tokens[rhs_start].kind == TOK_APOSTROPHE
                    && tokens[rhs_start + 1].kind == TOK_IDENT
                    && tokens[rhs_start + 2].kind == TOK_COLON
                    && tokens[rhs_start + 3].kind == TOK_KW_LOOP;
                if op == TOK_EQ && rhs_start < rhs_end && (tokens[rhs_start].kind == TOK_KW_LOOP || assign_lbl_loop) {
                    let lp_pos = if assign_lbl_loop { rhs_start + 3 } else { rhs_start };
                    pos = lp_pos + 1;
                    let hdr_pt = cpu_chain_pt(facts, &mut ctx, lp_pos as u32);
                    let exit_pt = cpu_alloc_pt(facts, lp_pos as u32);
                    if (lv as usize) < BCK_MAX_VARS && hdr_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[hdr_pt as usize] |= lbit;
                        facts.pt_def[hdr_pt as usize] |= lbit;
                        facts.pt_reinit[hdr_pt as usize] |= lbit;
                    }
                    if pos < limit && tokens[pos].kind == TOK_LBRACE {
                        pos += 1;
                        ctx.scope_depth += 1;
                        cpu_push_ctrl(&mut ctx, BCK_CTRL_LOOP, hdr_pt, exit_pt, lv, 0, 0);
                    } else {
                        ctx.cur_pt = exit_pt;
                    }
                    continue;
                }
                if op == TOK_EQ && rhs_start < rhs_end && tokens[rhs_start].kind == TOK_LBRACE {
                    let bpt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    if (lv as usize) < BCK_MAX_VARS && bpt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[bpt as usize] |= lbit;
                        facts.pt_def[bpt as usize] |= lbit;
                        facts.pt_reinit[bpt as usize] |= lbit;
                    }
                    pos = rhs_start + 1;
                    ctx.scope_depth += 1;
                    cpu_push_ctrl(&mut ctx, BCK_CTRL_BLOCK, bpt, BCK_NO_PT, lv, 0, 0);
                    continue;
                }

                if op == TOK_EQ && rhs_is_ref_rebind {
                    let apt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                    cpu_scan_expr(
                        tokens,
                        rhs_start,
                        rhs_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        apt,
                        lv,
                        false,
                        false,
                    );
                    if (lv as usize) < BCK_MAX_VARS && apt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[apt as usize] |= lbit;
                        facts.pt_def[apt as usize] |= lbit;
                        facts.pt_reinit[apt as usize] |= lbit;
                    }
                } else if op == TOK_EQ {
                    if cpu_range_has_ident(tokens, rhs_start, rhs_end) {
                        let rhs_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                        cpu_scan_expr(
                            tokens,
                            rhs_start,
                            rhs_end,
                            nc_hashes,
                            nc_mask,
                            cp_hashes,
                            cp_mask,
                            method_hashes,
                            method_kinds,
                            method_mask,
                            fn_ret_hashes,
                            fn_ret_kinds,
                            fn_ret_mask,
                            facts,
                            &ctx,
                            rhs_pt,
                            BCK_NO_VAR,
                            false,
                            false,
                        );
                    }
                    let lhs_pt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                    if (lv as usize) < BCK_MAX_VARS && lhs_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_mutated[lhs_pt as usize] |= lbit;
                        facts.pt_def[lhs_pt as usize] |= lbit;
                        facts.pt_reinit[lhs_pt as usize] |= lbit;
                    }
                } else {
                    if cpu_range_has_ident(tokens, rhs_start, rhs_end) {
                        let rhs_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                        cpu_scan_expr(
                            tokens,
                            rhs_start,
                            rhs_end,
                            nc_hashes,
                            nc_mask,
                            cp_hashes,
                            cp_mask,
                            method_hashes,
                            method_kinds,
                            method_mask,
                            fn_ret_hashes,
                            fn_ret_kinds,
                            fn_ret_mask,
                            facts,
                            &ctx,
                            rhs_pt,
                            BCK_NO_VAR,
                            false,
                            false,
                        );
                    }
                    let lhs_pt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                    if (lv as usize) < BCK_MAX_VARS && lhs_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_use[lhs_pt as usize] |= lbit;
                        facts.pt_mutated[lhs_pt as usize] |= lbit;
                    }
                }
            } else {
                if cpu_range_has_ident(tokens, rhs_start, rhs_end) {
                    let rhs_pt = cpu_chain_pt(facts, &mut ctx, rhs_start as u32);
                    cpu_scan_expr(
                        tokens,
                        rhs_start,
                        rhs_end,
                        nc_hashes,
                        nc_mask,
                        cp_hashes,
                        cp_mask,
                        method_hashes,
                        method_kinds,
                        method_mask,
                        fn_ret_hashes,
                        fn_ret_kinds,
                        fn_ret_mask,
                        facts,
                        &ctx,
                        rhs_pt,
                        BCK_NO_VAR,
                        false,
                        false,
                    );
                }
                let lhs_pt = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
                if tokens[stmt_start].kind == TOK_IDENT || cpu_is_self_val(tokens[stmt_start]) {
                    let lh = if cpu_is_self_val(tokens[stmt_start]) { BCK_HASH_SELF } else { tokens[stmt_start].data };
                    let lv = cpu_lookup_var(&ctx, facts.num_vars, lh);
                    if (lv as usize) < BCK_MAX_VARS && lhs_pt != BCK_NO_PT {
                        let lbit = 1u64 << lv;
                        facts.pt_use[lhs_pt as usize] |= lbit;
                        if (facts.var_is_ref_mask & lbit) != 0 {
                            if (facts.var_is_mut_ref_mask & lbit) == 0 {
                                facts.pt_ret_info[lhs_pt as usize] |= BCK_RET_IMMEDIATE_CONFLICT;
                            }
                        } else {
                            facts.pt_mutated[lhs_pt as usize] |= lbit;
                        }
                    }
                }
                let mut lp = stmt_start + 1;
                while lp < ep {
                    if tokens[lp].kind == TOK_LBRACKET {
                        let idx_end = cpu_skip_balanced(tokens, lp, ep, TOK_LBRACKET, TOK_RBRACKET);
                        if idx_end > lp + 1 {
                            cpu_scan_expr(
                                tokens,
                                lp + 1,
                                idx_end - 1,
                                nc_hashes,
                                nc_mask,
                                cp_hashes,
                                cp_mask,
                                method_hashes,
                                method_kinds,
                                method_mask,
                                fn_ret_hashes,
                                fn_ret_kinds,
                                fn_ret_mask,
                                facts,
                                &ctx,
                                lhs_pt,
                                BCK_NO_VAR,
                                false,
                                false,
                            );
                        }
                        lp = idx_end;
                        continue;
                    }
                    lp += 1;
                }
            }
        } else if stmt_start < stmt_end {
            let ept = cpu_chain_pt(facts, &mut ctx, stmt_start as u32);
            let do_ret = is_block_tail && top.is_tail_ctx != 0;
            let tgt = if is_block_tail { top.assign_target } else { BCK_NO_VAR };
            let is_let_t = is_block_tail && (top.assign_flags & 1) != 0;
            cpu_scan_expr(
                tokens,
                stmt_start,
                stmt_end,
                nc_hashes,
                nc_mask,
                cp_hashes,
                cp_mask,
                method_hashes,
                method_kinds,
                method_mask,
                fn_ret_hashes,
                fn_ret_kinds,
                fn_ret_mask,
                facts,
                &ctx,
                ept,
                tgt,
                is_let_t,
                do_ret,
            );
            if is_block_tail && (tgt as usize) < BCK_MAX_VARS && ept != BCK_NO_PT {
                let tbit = 1u64 << tgt;
                facts.pt_def[ept as usize] |= tbit;
                facts.pt_reinit[ept as usize] |= tbit;
                if (top.assign_flags & 2) != 0 {
                    facts.pt_mutated[ept as usize] |= tbit;
                }
            }
            if is_block_tail && (top.assign_flags & 4) != 0 {
                ctx.cur_pt = BCK_NO_PT;
            }
        }

        pos = stmt_end;
        if pos < limit && tokens[pos].kind == TOK_SEMI {
            pos += 1;
        }
        if pos <= guard && (pos >= limit || tokens[pos].kind != TOK_RBRACE) {
            pos = guard + 1;
        }
    }
}

fn cpu_solve_polonius(facts: &BckFnFacts) -> BckFnResult {
    let mut res = BckFnResult {
        error_code: ERR_NONE,
        error_tok: 0,
        num_points: facts.num_points,
        num_vars: facts.num_vars,
        num_loans: facts.num_loans,
        num_edges: facts.num_edges,
        liveness_iters: 0,
        solver_iters: 0,
    };

    if (facts.fn_flags & BCK_FN_SKIPPED) != 0 || facts.num_points == 0 {
        return res;
    }
    if facts.early_err_code != ERR_NONE {
        res.error_code = facts.early_err_code;
        res.error_tok = facts.early_err_tok;
        return res;
    }

    let p_cnt = (facts.num_points as usize).min(BCK_MAX_POINTS);
    let v_cnt = (facts.num_vars as usize).min(BCK_MAX_VARS);
    let l_cnt = (facts.num_loans as usize).min(BCK_MAX_LOANS);
    let e_cnt = (facts.num_edges as usize).min(BCK_MAX_EDGES);
    let s_cnt = (facts.num_subsets as usize).min(BCK_MAX_SUBSETS);

    let mut var_all_loans = [0u32; BCK_MAX_VARS];
    let mut var_mut_loans = [0u32; BCK_MAX_VARS];
    let mut origin_loans = [0u32; BCK_MAX_VARS];
    origin_loans[..v_cnt].copy_from_slice(&facts.var_init_loans[..v_cnt]);

    for l in 0..l_cnt {
        let lv = facts.loan_var[l] as usize;
        if lv < v_cnt {
            let lbit = 1u32 << l;
            var_all_loans[lv] |= lbit;
            if (facts.loan_mut_mask & lbit) != 0 {
                var_mut_loans[lv] |= lbit;
            }
        }
    }

    if s_cnt > 0 && l_cnt > 0 {
        for _ in 0..=BCK_MAX_SUBSETS {
            let mut changed = false;
            for s in 0..s_cnt {
                let packed = facts.subsets[s];
                let from_v = ((packed >> 8) & 0xFF) as usize;
                let to_v = (packed & 0xFF) as usize;
                if from_v < v_cnt && to_v < v_cnt {
                    let next_o = origin_loans[to_v] | origin_loans[from_v];
                    if next_o != origin_loans[to_v] {
                        origin_loans[to_v] = next_o;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut vars_with_origins = 0u64;
    for (v, &ol) in origin_loans.iter().enumerate().take(v_cnt) {
        if ol != 0 {
            vars_with_origins |= 1u64 << v;
        }
    }

    let mut state_in = [0u64; BCK_MAX_POINTS];
    let mut state_out = [0u64; BCK_MAX_POINTS];
    let mut active_origin_loans = [0u32; BCK_MAX_POINTS];
    let mut loan_live_in = [0u32; BCK_MAX_POINTS];
    let mut loan_live_out = [0u32; BCK_MAX_POINTS];

    // Backward liveness fixed point (Polonius NLL)
    let mut live_iters = 0u32;
    if vars_with_origins != 0 {
        state_in[..p_cnt].copy_from_slice(&facts.pt_use[..p_cnt]);
        for _ in 0..(BCK_MAX_POINTS + 2) {
            live_iters += 1;
            let mut changed = false;
            for e in 0..e_cnt {
                let packed = facts.edges[e];
                let from_p = ((packed >> 8) & 0xFF) as usize;
                let to_p = (packed & 0xFF) as usize;
                if from_p < p_cnt && to_p < p_cnt {
                    let next_out = state_out[from_p] | state_in[to_p];
                    if next_out != state_out[from_p] {
                        state_out[from_p] = next_out;
                        let next_in = facts.pt_use[from_p] | (next_out & !facts.pt_def[from_p]);
                        state_in[from_p] = next_in;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for p in 0..p_cnt {
            let live_refs = state_in[p] & vars_with_origins;
            let mut act = 0u32;
            if live_refs != 0 {
                for (v, &ol) in origin_loans.iter().enumerate().take(v_cnt) {
                    if (live_refs & (1u64 << v)) != 0 {
                        act |= ol;
                    }
                }
            }
            active_origin_loans[p] = act;
        }
    }
    res.liveness_iters = live_iters;

    // Forward Polonius loan propagation fixed point
    let mut solve_iters = 0u32;
    loan_live_out[..p_cnt].copy_from_slice(&facts.pt_loan_issued[..p_cnt]);
    if l_cnt > 0 && vars_with_origins != 0 {
        for _ in 0..(BCK_MAX_POINTS + 2) {
            solve_iters += 1;
            let mut changed = false;
            for e in 0..e_cnt {
                let packed = facts.edges[e];
                let from_p = ((packed >> 8) & 0xFF) as usize;
                let to_p = (packed & 0xFF) as usize;
                if from_p < p_cnt && to_p < p_cnt {
                    let flowed = loan_live_out[from_p] & active_origin_loans[to_p];
                    let next_in = loan_live_in[to_p] | flowed;
                    if next_in != loan_live_in[to_p] {
                        loan_live_in[to_p] = next_in;
                        loan_live_out[to_p] = next_in | facts.pt_loan_issued[to_p];
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Forward move-state fixed point
    let move_mask = facts.var_is_move_mask;
    for p in 0..p_cnt {
        state_in[p] = 0;
        state_out[p] = facts.pt_moved[p] & move_mask;
    }
    if move_mask != 0 {
        for _ in 0..(BCK_MAX_POINTS + 2) {
            solve_iters += 1;
            let mut changed = false;
            for e in 0..e_cnt {
                let packed = facts.edges[e];
                let from_p = ((packed >> 8) & 0xFF) as usize;
                let to_p = (packed & 0xFF) as usize;
                if from_p < p_cnt && to_p < p_cnt {
                    let next_in = state_in[to_p] | state_out[from_p];
                    if next_in != state_in[to_p] {
                        state_in[to_p] = next_in;
                        state_out[to_p] = ((next_in & !facts.pt_reinit[to_p]) | facts.pt_moved[to_p]) & move_mask;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    res.solver_iters = solve_iters;

    // Error rule evaluation
    for p in 0..p_cnt {
        let rinfo = facts.pt_ret_info[p];
        let ptok = facts.pt_tok[p];

        if (rinfo & BCK_RET_IMMEDIATE_UAM) != 0 {
            res.error_code = ERR_USE_AFTER_MOVE;
            res.error_tok = ptok;
            break;
        }
        if (rinfo & BCK_RET_IMMEDIATE_CONFLICT) != 0 {
            res.error_code = ERR_BORROW_CONFLICT;
            res.error_tok = ptok;
            break;
        }
        if (rinfo & (BCK_RET_DIRECT_LOCAL_REF | BCK_RET_IMMEDIATE_DANGLING)) != 0 {
            res.error_code = ERR_DANGLING_REF;
            res.error_tok = ptok;
            break;
        }

        let moved_in_p = state_in[p];
        if moved_in_p != 0 {
            let used_or_borr = facts.pt_use[p] | facts.pt_moved[p] | facts.pt_borrow_imm[p] | facts.pt_borrow_mut[p];
            if (used_or_borr & moved_in_p) != 0 {
                res.error_code = ERR_USE_AFTER_MOVE;
                res.error_tok = ptok;
                break;
            }
        }

        let active_loans = loan_live_in[p];
        if active_loans != 0 {
            let mut_access = facts.pt_mutated[p] | facts.pt_borrow_mut[p] | facts.pt_moved[p];
            let imm_access = facts.pt_borrow_imm[p] | facts.pt_use[p];
            let touched = mut_access | imm_access;
            let mut found_conflict = false;
            if touched != 0 {
                for v in 0..v_cnt {
                    let vbit = 1u64 << v;
                    if (touched & vbit) == 0 {
                        continue;
                    }
                    let loans_v = active_loans & var_all_loans[v];
                    if loans_v == 0 {
                        continue;
                    }
                    if (mut_access & vbit) != 0 {
                        found_conflict = true;
                        break;
                    }
                    let mut_loans_v = active_loans & var_mut_loans[v];
                    if mut_loans_v != 0 && (imm_access & vbit) != 0 {
                        found_conflict = true;
                        break;
                    }
                }
            }
            if found_conflict {
                res.error_code = ERR_BORROW_CONFLICT;
                res.error_tok = ptok;
                break;
            }
        }

        let rv = (rinfo & BCK_RET_VAR_MASK) as usize;
        if rv < v_cnt {
            let live_here = loan_live_in[p] | facts.pt_loan_issued[p];
            let escaping = origin_loans[rv] & live_here & facts.loan_local_mask;
            if escaping != 0 {
                res.error_code = ERR_DANGLING_REF;
                res.error_tok = ptok;
                break;
            }
        }
    }

    res
}

// =============================================================================
// UNIT TESTS (CPU POLONIUS REFERENCE + AGX SAFETY + METAL GPU VERIFICATION)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytecode::fnv1a_32;

    const POLONIUS_CASES: &[(&str, &str, u32)] = &[
        // --- Required Polonius NLL & Borrow Conflict Cases ---
        ("valid_nll", "fn ok() -> i64 { let mut x = 1; let r = &x; let y = *r; x = 2; y + x }", ERR_NONE),
        (
            "conflict_mut_while_shared_live",
            "fn bad() -> i64 { let mut x = 1; let r = &x; x = 2; *r }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "conflict_two_mut",
            "fn bad() -> i64 { let mut x = 1; let r1 = &mut x; let r2 = &mut x; *r1 + *r2 }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "conflict_shared_and_mut",
            "fn bad() -> i64 { let mut x = 1; let r1 = &x; let r2 = &mut x; *r1 + *r2 }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "conflict_mut_and_shared",
            "fn bad() -> i64 { let mut x = 1; let r1 = &mut x; let r2 = &x; *r1 + *r2 }",
            ERR_BORROW_CONFLICT,
        ),
        ("valid_two_shared", "fn ok() -> i64 { let x = 1; let r1 = &x; let r2 = &x; *r1 + *r2 }", ERR_NONE),
        (
            "valid_two_mut_sequential_nll",
            "fn ok() -> i64 { let mut x = 1; let r1 = &mut x; *r1 = 10; let r2 = &mut x; *r2 = 20; x }",
            ERR_NONE,
        ),
        (
            "valid_ref_rebind_nll",
            "fn ok() -> i64 { let mut x = 1; let y = 2; let mut r = &x; let a = *r; r = &y; x = 10; a + *r + x }",
            ERR_NONE,
        ),
        (
            "conflict_copied_ref_origin_subset",
            "fn bad() -> i64 { let mut x = 1; let r1 = &x; let r2 = r1; x = 2; *r2 }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "conflict_read_during_mut_borrow",
            "fn bad() -> i64 { let mut x = 1; let r = &mut x; let y = x; *r = 5; y }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "conflict_write_behind_shared_ref",
            "fn bad() -> i64 { let x = 1; let r = &x; *r = 5; *r }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "conflict_same_call_two_mut",
            "fn f(a: &mut i64, b: &mut i64) -> i64 { *a + *b } fn bad() -> i64 { let mut x = 1; f(&mut x, &mut x) }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "valid_same_call_two_shared",
            "fn f(a: &i64, b: &i64) -> i64 { *a + *b } fn ok() -> i64 { let x = 1; f(&x, &x) }",
            ERR_NONE,
        ),
        (
            "conflict_loop_carried_borrow",
            "fn bad() -> i64 { let mut x = 1; let r = &x; let mut i = 0; while i < 3 { let v = *r; x = v + 1; i += 1; } 0 }",
            ERR_BORROW_CONFLICT,
        ),
        ("valid_nll_rhs_before_lhs", "fn ok() -> i64 { let mut x = 1; let r = &x; x = *r; x }", ERR_NONE),
        (
            "conflict_rhs_still_live_after_assign",
            "fn bad() -> i64 { let mut x = 1; let r = &x; x = *r; *r }",
            ERR_BORROW_CONFLICT,
        ),
        // --- Move Semantics, Branches, Re-init, and Loop Back-Edges ---
        (
            "uam_struct_consume",
            "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; consume(p); p.x }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "uam_if_branch_move",
            "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn bad(c: bool) -> i64 { let p = Point { x: 1, y: 2 }; if c { consume(p); } p.x }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "valid_move_then_reinit",
            "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let mut p = Point { x: 1, y: 2 }; consume(p); p = Point { x: 3, y: 4 }; p.x }",
            ERR_NONE,
        ),
        (
            "uam_loop_backedge_move",
            "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; let mut i = 0; while i < 3 { consume(p); i += 1; } 0 }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "valid_loop_move_and_reinit",
            "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let mut p = Point { x: 1, y: 2 }; let mut i = 0; \
             while i < 3 { consume(p); p = Point { x: i, y: i }; i += 1; } p.x }",
            ERR_NONE,
        ),
        (
            "valid_loop_move_then_break",
            "struct Point { x: i64, y: i64 } fn consume(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let p = Point { x: 1, y: 2 }; let mut i = 0; \
             while i < 3 { if i == 1 { consume(p); break; } i += 1; } 0 }",
            ERR_NONE,
        ),
        (
            "valid_copy_derive_struct",
            "#[derive(Copy, Clone)] struct Small { x: i64 } fn take(s: Small) -> i64 { s.x } \
             fn ok() -> i64 { let s = Small { x: 1 }; take(s); s.x }",
            ERR_NONE,
        ),
        (
            "uam_cross_fn_noncopy_return",
            "struct Point { x: i64, y: i64 } fn make_pt() -> Point { Point { x: 1, y: 2 } } \
             fn eat(p: Point) -> i64 { p.x } fn bad() -> i64 { let p = make_pt(); eat(p); p.x }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "uam_vec_move",
            "fn eat(v: Vec<i64>) -> i64 { 0 } fn bad() -> i64 { let v = Vec::new(); eat(v); v.len() }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "conflict_for_iterator_invalidation",
            "fn bad() -> i64 { let mut v = Vec::new(); for x in &v { v.push(1); } 0 }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "valid_box_deref_multi_read",
            "fn ok() -> i64 { let b = Box::new(5); let x = *b; let y = *b; x + y }",
            ERR_NONE,
        ),
        (
            "uam_box_move_then_deref",
            "fn eat_box(b: Box<i64>) -> i64 { *b } fn bad() -> i64 { let b = Box::new(5); eat_box(b); *b }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "uam_borrow_after_move",
            "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; eat(p); let r = &p; r.x }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "conflict_move_while_borrowed",
            "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; let r = &p; eat(p); r.x }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "uam_double_move_same_call",
            "struct Point { x: i64, y: i64 } fn two(a: Point, b: Point) -> i64 { a.x + b.x } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; two(p, p) }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "valid_reinit_both_branches",
            "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn ok(c: bool) -> i64 { let mut p = Point { x: 1, y: 2 }; eat(p); \
             if c { p = Point { x: 3, y: 4 }; } else { p = Point { x: 5, y: 6 }; } p.x }",
            ERR_NONE,
        ),
        (
            "uam_reinit_only_one_branch",
            "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad(c: bool) -> i64 { let mut p = Point { x: 1, y: 2 }; eat(p); \
             if c { p = Point { x: 3, y: 4 }; } p.x }",
            ERR_USE_AFTER_MOVE,
        ),
        // --- Dangling Reference Checks ---
        ("dangling_direct_return", "fn bad() -> &i64 { let x = 5; return &x; }", ERR_DANGLING_REF),
        ("dangling_indirect_tail", "fn bad() -> &i64 { let x = 5; let r = &x; r }", ERR_DANGLING_REF),
        (
            "dangling_chained_ref",
            "fn bad() -> &i64 { let x = 5; let r1 = &x; let r2 = r1; return r2; }",
            ERR_DANGLING_REF,
        ),
        (
            "dangling_conditional_branch",
            "fn bad(p: &i64, c: bool) -> &i64 { let x = 5; let r = if c { p } else { &x }; r }",
            ERR_DANGLING_REF,
        ),
        ("dangling_val_param_ref", "fn bad(x: i64) -> &i64 { &x }", ERR_DANGLING_REF),
        ("valid_return_param_ref", "fn ok(x: &i64) -> &i64 { x }", ERR_NONE),
        ("valid_return_param_ref_via_local", "fn ok(x: &i64) -> &i64 { let r = x; r }", ERR_NONE),
        ("valid_return_param_field_ref", "struct Point { x: i64, y: i64 } fn ok(p: &Point) -> &i64 { &p.x }", ERR_NONE),
        // --- Methods, Match Arms, Ref-Returning Callees, and Shadowing ---
        (
            "conflict_impl_mut_method_while_borrowed",
            "struct Point { x: i64, y: i64 } impl Point { fn bump(&mut self) { self.x += 1; } } \
             fn bad() -> i64 { let mut p = Point { x: 1, y: 2 }; let r = &p; p.bump(); r.x }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "valid_impl_mut_method_nll",
            "struct Point { x: i64, y: i64 } impl Point { fn bump(&mut self) { self.x += 1; } } \
             fn ok() -> i64 { let mut p = Point { x: 1, y: 2 }; let r = &p; let a = r.x; p.bump(); a + p.x }",
            ERR_NONE,
        ),
        (
            "uam_impl_by_value_self_method",
            "struct Point { x: i64, y: i64 } impl Point { fn into_x(self) -> i64 { self.x } } \
             fn bad() -> i64 { let p = Point { x: 1, y: 2 }; let a = p.into_x(); a + p.y }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "valid_impl_ref_self_return_field",
            "struct Point { x: i64, y: i64 } impl Point { fn get_x(&self) -> &i64 { &self.x } }",
            ERR_NONE,
        ),
        (
            "dangling_impl_val_self_return_field",
            "struct Point { x: i64, y: i64 } impl Point { fn bad_x(self) -> &i64 { &self.x } }",
            ERR_DANGLING_REF,
        ),
        (
            "dangling_match_arm_local_ref",
            "fn bad(p: &i64, c: i64) -> &i64 { let x = 5; match c { 0 => p, _ => &x } }",
            ERR_DANGLING_REF,
        ),
        (
            "valid_match_arm_param_refs",
            "fn ok(p: &i64, q: &i64, c: i64) -> &i64 { match c { 0 => p, _ => q } }",
            ERR_NONE,
        ),
        (
            "uam_match_arm_move",
            "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn bad(c: i64) -> i64 { let p = Point { x: 1, y: 2 }; match c { 0 => { eat(p); 1 }, _ => 2 }; p.x }",
            ERR_USE_AFTER_MOVE,
        ),
        (
            "valid_scalar_call_borrowing_does_not_escape",
            "fn sum(a: &i64) -> i64 { *a } fn ok() -> i64 { let mut x = 1; let n = sum(&x); x = 5; n + x }",
            ERR_NONE,
        ),
        (
            "conflict_ref_call_borrowing_propagates",
            "fn pick(a: &i64, b: &i64) -> &i64 { a } \
             fn bad() -> i64 { let mut x = 1; let y = 2; let r = pick(&x, &y); x = 5; *r }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "valid_shadow_after_move",
            "struct Point { x: i64, y: i64 } fn eat(p: Point) -> i64 { p.x } \
             fn ok() -> i64 { let p = Point { x: 1, y: 2 }; eat(p); let p = 42; p + 1 }",
            ERR_NONE,
        ),
        (
            "conflict_array_return_type_fn",
            "fn bad_arr() -> [i64; 4] { let mut x = 1; let r = &x; x = 2; [*r, 0, 0, 0] }",
            ERR_BORROW_CONFLICT,
        ),
        (
            "conflict_chained_method_double_mut_arg",
            "struct A { b: B } struct B { v: i64 } impl B { fn take(&self, x: &mut i64, y: &mut i64) -> i64 { *x + *y } } \
             fn bad(a: A) -> i64 { let mut x = 1; a.b.take(&mut x, &mut x) }",
            ERR_BORROW_CONFLICT,
        ),
    ];

    #[test]
    fn test_fnv1a_hash_constants_match() {
        let pairs: &[(&[u8], u32)] = &[
            (b"Vec", BCK_HASH_VEC),
            (b"Box", BCK_HASH_BOX),
            (b"String", BCK_HASH_STRING),
            (b"Copy", BCK_HASH_COPY),
            (b"derive", BCK_HASH_DERIVE),
            (b"self", BCK_HASH_SELF),
            (b"Self", BCK_HASH_SELF_TY),
            (b"vec", BCK_HASH_VEC_MAC),
            (b"i64", BCK_HASH_I64),
            (b"u64", BCK_HASH_U64),
            (b"i32", BCK_HASH_I32),
            (b"u32", BCK_HASH_U32),
            (b"i16", BCK_HASH_I16),
            (b"u16", BCK_HASH_U16),
            (b"i8", BCK_HASH_I8),
            (b"u8", BCK_HASH_U8),
            (b"isize", BCK_HASH_ISIZE),
            (b"usize", BCK_HASH_USIZE),
            (b"f32", BCK_HASH_F32),
            (b"f64", BCK_HASH_F64),
            (b"bool", BCK_HASH_BOOL),
            (b"char", BCK_HASH_CHAR),
            (b"push", BCK_HASH_PUSH),
            (b"pop", BCK_HASH_POP),
            (b"clear", BCK_HASH_CLEAR),
            (b"insert", BCK_HASH_INSERT),
            (b"remove", BCK_HASH_REMOVE),
            (b"sort", BCK_HASH_SORT),
            (b"extend", BCK_HASH_EXTEND),
            (b"swap", BCK_HASH_SWAP),
            (b"reverse", BCK_HASH_REVERSE),
            (b"fill", BCK_HASH_FILL),
            (b"as_mut_slice", BCK_HASH_AS_MUT_SLICE),
            (b"split_at_mut", BCK_HASH_SPLIT_AT_MUT),
            (b"get_mut", BCK_HASH_GET_MUT),
            (b"extend_from_slice", BCK_HASH_EXTEND_FROM_SLICE),
            (b"chunks_mut", BCK_HASH_CHUNKS_MUT),
            (b"push_back", BCK_HASH_PUSH_BACK),
            (b"push_front", BCK_HASH_PUSH_FRONT),
            (b"pop_front", BCK_HASH_POP_FRONT),
            (b"pop_back", BCK_HASH_POP_BACK),
            (b"front_mut", BCK_HASH_FRONT_MUT),
            (b"back_mut", BCK_HASH_BACK_MUT),
            (b"iter", BCK_HASH_ITER),
            (b"iter_mut", BCK_HASH_ITER_MUT),
            (b"bytes", BCK_HASH_BYTES),
            (b"chars", BCK_HASH_CHARS),
            (b"lines", BCK_HASH_LINES),
            (b"split_whitespace", BCK_HASH_SPLIT_WHITESPACE),
            (b"split", BCK_HASH_SPLIT),
            (b"windows", BCK_HASH_WINDOWS),
            (b"chunks", BCK_HASH_CHUNKS),
            (b"__eris_fmt_push", BCK_HASH_ERIS_FMT_PUSH),
            (b"HashMap", BCK_HASH_HASHMAP),
            (b"HashSet", BCK_HASH_HASHSET),
            (b"BTreeMap", BCK_HASH_BTREEMAP),
            (b"BTreeSet", BCK_HASH_BTREESET),
            (b"pop_first", BCK_HASH_POP_FIRST),
            (b"pop_last", BCK_HASH_POP_LAST),
            (b"retain", BCK_HASH_RETAIN),
            (b"println", BCK_HASH_PRINTLN),
            (b"eprintln", BCK_HASH_EPRINTLN),
            (b"print", BCK_HASH_PRINT),
            (b"eprint", BCK_HASH_EPRINT),
            (b"format", BCK_HASH_FORMAT),
            (b"assert", BCK_HASH_ASSERT),
            (b"assert_eq", BCK_HASH_ASSERT_EQ),
            (b"assert_ne", BCK_HASH_ASSERT_NE),
            (b"dbg", BCK_HASH_DBG),
            (b"__eris_write_i64", BCK_HASH_ERIS_WRITE_I64),
        ];
        for &(name, expected) in pairs {
            assert_eq!(fnv1a_32(name), expected, "FNV-1a mismatch for {:?}", std::str::from_utf8(name));
        }
    }

    #[test]
    fn test_shader_kernel_exports_and_agx_safety() {
        let code_only: String =
            SHADER_BORROWCK.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");

        for &k in BORROWCK_KERNELS {
            let needle = format!("kernel void {}(", k);
            assert!(code_only.contains(&needle), "BORROWCK_KERNELS entry '{}' missing from borrowck.metal", k);
        }
        assert!(!code_only.contains("nullptr"), "AGX violation: nullptr found in borrowck.metal");
        assert!(!code_only.contains("switch"), "Avoid switch statements in borrowck.metal");
        assert!(!code_only.contains("uchar"), "No uchar allowed in borrowck.metal");
        assert!(!code_only.contains("for (int "), "All loops must be strictly forward uint loops");
        assert!(!code_only.contains("--"), "AGX violation: decrement operator found in borrowck.metal");
    }

    #[test]
    fn test_cpu_reference_polonius_suite() {
        for &(name, src, expected_code) in POLONIUS_CASES {
            let errs = check_source_cpu_reference(src.as_bytes());
            if expected_code == ERR_NONE {
                assert!(errs.is_empty(), "[{}] expected 0 errors, got {:?}", name, errs);
            } else {
                assert!(
                    errs.iter().any(|e| e.code == expected_code),
                    "[{}] expected error code {}, got {:?}",
                    name,
                    expected_code,
                    errs
                );
            }
        }
    }

    #[test]
    fn test_multi_function_batch_cpu_reference() {
        let src = r#"
            struct Point { x: i64, y: i64 }
            fn consume(p: Point) -> i64 { p.x }
            fn ok_nll() -> i64 { let mut x = 1; let r = &x; let y = *r; x = 2; y + x }
            fn bad_uam() -> i64 { let p = Point { x: 1, y: 2 }; consume(p); p.x }
            fn bad_conflict() -> i64 { let mut x = 1; let r = &x; x = 2; *r }
            fn bad_dangling() -> &i64 { let x = 5; let r = &x; r }
            fn ok_param(x: &i64) -> &i64 { x }
        "#;
        let errs = check_source_cpu_reference(src.as_bytes());
        assert_eq!(errs.len(), 3, "expected exactly 3 errors across 6 functions, got {:?}", errs);
        assert_eq!(errs[0].fn_name, "bad_uam");
        assert_eq!(errs[0].code, ERR_USE_AFTER_MOVE);
        assert_eq!(errs[1].fn_name, "bad_conflict");
        assert_eq!(errs[1].code, ERR_BORROW_CONFLICT);
        assert_eq!(errs[2].fn_name, "bad_dangling");
        assert_eq!(errs[2].code, ERR_DANGLING_REF);
    }

    #[test]
    fn test_gpu_metal_borrowck_parity_and_parallel_scale() {
        let checker = match GpuBorrowChecker::new() {
            Ok(c) => c,
            Err(e) if e.contains("No Apple Metal GPU device available") => {
                // Skip cleanly only when running inside a sandbox/headless environment without a Metal device.
                return;
            }
            Err(e) => panic!("GpuBorrowChecker Metal initialization/shader compilation failed: {}", e),
        };

        // 1. Verify bit-for-bit parity between Metal GPU and CPU reference across all 52 Polonius cases
        for &(name, src, expected_code) in POLONIUS_CASES {
            let cpu_errs = check_source_cpu_reference(src.as_bytes());
            let gpu_res = checker
                .check_source(src.as_bytes())
                .unwrap_or_else(|e| panic!("[{}] GPU borrowck failed: {}", name, e));

            let cpu_codes: Vec<u32> = cpu_errs.iter().map(|e| e.code).collect();
            let gpu_codes: Vec<u32> = gpu_res.errors.iter().map(|e| e.code).collect();
            assert_eq!(gpu_codes, cpu_codes, "[{}] GPU vs CPU error code mismatch", name);

            if expected_code == ERR_NONE {
                assert!(gpu_res.errors.is_empty(), "[{}] GPU expected 0 errors, got {:?}", name, gpu_res.errors);
            } else {
                assert!(
                    gpu_res.errors.iter().any(|e| e.code == expected_code),
                    "[{}] GPU expected error {}, got {:?}",
                    name,
                    expected_code,
                    gpu_res.errors
                );
            }
        }

        // 2. Parallel multi-function stress test (200 functions checked simultaneously on Metal GPU)
        let mut big = String::from("struct Point { x: i64, y: i64 }\nfn consume(p: Point) -> i64 { p.x }\n");
        for i in 0..100 {
            big.push_str(&format!(
                "fn ok_fn_{i}() -> i64 {{ let mut x = {i}; let r = &x; let y = *r; x = {i} + 1; y + x }}\n"
            ));
            big.push_str(&format!("fn bad_fn_{i}() -> i64 {{ let p = Point {{ x: {i}, y: 2 }}; consume(p); p.x }}\n"));
        }
        let res = checker.check_source(big.as_bytes()).expect("GPU 201-fn batch check failed");
        assert_eq!(res.functions_checked, 201);
        assert_eq!(res.errors.len(), 100);
        for (i, err) in res.errors.iter().enumerate() {
            assert_eq!(err.fn_name, format!("bad_fn_{}", i));
            assert_eq!(err.code, ERR_USE_AFTER_MOVE);
        }
    }

    #[test]
    fn test_m9_borrowck_copy_meta_write_borrow_and_labeled_destructure() {
        // 1. Extra Copy type hashes allow reusing stripped-attribute Copy structs after destructure/call
        let src_copy = r#"
            struct Pt { x: i64, y: i64 }
            fn take_pt(p: Pt) -> i64 { p.x + p.y }
            fn main() -> i64 {
                let p = Pt { x: 3, y: 4 };
                let Pt { x, y: mut py } = p;
                py += x;
                let a = take_pt(p);
                a + py + p.x
            }
        "#;
        let raw = lexer_fast::cpu_reference_lex(src_copy.as_bytes());
        let toks: Vec<Token> =
            raw.into_iter().map(|(kind, offset, len, data, _)| Token { kind, offset, len, data }).collect();
        let bd = cpu_compute_brace_depth(&toks);
        // Without extra Copy hash, Pt is non-Copy -> use after move
        let errs_nc = check_tokens_with_copy_types_cpu_reference(src_copy.as_bytes(), &toks, &bd, &[]);
        assert!(errs_nc.iter().any(|e| e.code == ERR_USE_AFTER_MOVE));
        // With extra Copy hash, Pt is Copy -> zero errors!
        let errs_cp = check_tokens_with_copy_types_cpu_reference(src_copy.as_bytes(), &toks, &bd, &[fnv1a_32(b"Pt")]);
        assert!(errs_cp.is_empty(), "expected 0 errors for Copy struct, got {:?}", errs_cp);

        // 2. `__eris_write_i64` (println! expansion) borrows non-Copy String rather than moving it,
        //    while real by-value call still moves and triggers ERR_USE_AFTER_MOVE!
        let src_ok = r#"
            struct String { ptr: i64, len: i64, cap: i64 }
            fn main() -> i64 {
                let s = String { ptr: 0, len: 0, cap: 0 };
                __eris_write_i64(s);
                let mut total = s.len;
                let found = 'outer: loop {
                    for &x in &[1, 2, 3] {
                        total += x;
                        if total > 2 { break 'outer total; }
                    }
                };
                found
            }
        "#;
        let errs_ok = check_source_cpu_reference(src_ok.as_bytes());
        assert!(errs_ok.is_empty(), "expected 0 errors, got {:?}", errs_ok);

        let src_bad = r#"
            struct String { ptr: i64, len: i64, cap: i64 }
            fn consume(s: String) -> i64 { s.len }
            fn main() -> i64 {
                let s = String { ptr: 0, len: 0, cap: 0 };
                let a = consume(s);
                a + s.len
            }
        "#;
        let errs_bad = check_source_cpu_reference(src_bad.as_bytes());
        assert!(errs_bad.iter().any(|e| e.code == ERR_USE_AFTER_MOVE));
    }
}
