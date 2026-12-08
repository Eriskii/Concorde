//! GPU generics & prefix-sum/gather monomorphization engine (Track 2).
//!
//! Operates directly on flat GPU `Token[]` + `tok_hi32[]` buffers before frontend lowering,
//! transforming generic Rust (`fn`, `struct`, `enum`, and `impl<T>`) into dense, concrete,
//! monomorphized Rust tokens completely on the Apple Silicon GPU via:
//!
//! - **Pass M1** (`mono_mark_generics`, `mono_scatter_generic_starts`, `mono_extract_generic_defs`,
//!   `mono_mark_template_ranges`, `mono_non_template_flags`, `mono_compact_initial`):
//!   Detects top-level generic definitions in parallel, builds a lock-free GPU generic symbol table,
//!   marks template token ranges in O(1)/def via difference-array prefix scan, and compacts the
//!   initial concrete token stream.
//! - **Pass M2** (`mono_discover_and_mark_sites`, `mono_enqueue_impls`):
//!   1 GPU thread per token discovers turbofish calls/literals (`id::<i64>`, `Pair::<i64, i64>`,
//!   `Maybe::<i64>::Some`) and type-context instantiations (`Pair<i64, bool>`, nested
//!   `Boxed<Boxed<i64>>` with `>>` splitting), deduplicates via a persistent wait-free GPU
//!   open-addressing hash table, and marks disjoint rewrite/drop/split actions.
//! - **Pass M3** (`mono_actions_to_keep`, `mono_compact_rewritten`):
//!   Parallel prefix-sum stream compaction applying call/type-site rewrites to deterministic
//!   mangled hashes.
//! - **Pass M4** (`mono_calc_inst_sizes`, `encode_scan_u32`, `mono_expand_insts`):
//!   Computes exact specialized token counts per new instantiation, prefix-sums output offsets,
//!   and launches 1 GPU thread per expanded output token for O(1) index-mapped parallel gather
//!   with definition renaming and generic type-parameter substitution.
//!
//! An iterative GPU fixpoint loop handles arbitrary transitive chains (`foo<T> -> bar::<T>`)
//! and nested generic types (`Boxed<Boxed<i64>>`) while deduplicating recursive generics cleanly.

#![allow(dead_code)]

use std::collections::HashMap;

use crate::bytecode::{
    ERR_NONE, SCAN_TG_SIZE, TOK_AMP, TOK_AMP_AMP, TOK_AMP_EQ, TOK_APOSTROPHE, TOK_ARROW, TOK_AT, TOK_BANG, TOK_BANG_EQ,
    TOK_CARET, TOK_CARET_EQ, TOK_CHAR, TOK_COLON, TOK_COLON_COLON, TOK_COMMA, TOK_DOT, TOK_DOT_DOT, TOK_DOT_DOT_EQ,
    TOK_EQ, TOK_EQ_EQ, TOK_FAT_ARROW, TOK_GE, TOK_GT, TOK_HASH, TOK_IDENT, TOK_INT, TOK_KW_AS, TOK_KW_BREAK,
    TOK_KW_CONST, TOK_KW_CONTINUE, TOK_KW_ELSE, TOK_KW_ENUM, TOK_KW_FALSE, TOK_KW_FN, TOK_KW_FOR, TOK_KW_IF,
    TOK_KW_IMPL, TOK_KW_IN, TOK_KW_LET, TOK_KW_LOOP, TOK_KW_MATCH, TOK_KW_MOD, TOK_KW_MUT, TOK_KW_PUB, TOK_KW_REF,
    TOK_KW_RETURN, TOK_KW_SELF_TY, TOK_KW_SELF_VAL, TOK_KW_STRUCT, TOK_KW_TRAIT, TOK_KW_TRUE, TOK_KW_TYPE, TOK_KW_USE,
    TOK_KW_WHERE, TOK_KW_WHILE, TOK_LBRACE, TOK_LBRACKET, TOK_LE, TOK_LPAREN, TOK_LT, TOK_MINUS, TOK_MINUS_EQ,
    TOK_PERCENT, TOK_PERCENT_EQ, TOK_PIPE, TOK_PIPE_EQ, TOK_PIPE_PIPE, TOK_PLUS, TOK_PLUS_EQ, TOK_QUESTION, TOK_RBRACE,
    TOK_RBRACKET, TOK_RPAREN, TOK_SEMI, TOK_SHL, TOK_SHL_EQ, TOK_SHR, TOK_SHR_EQ, TOK_SLASH, TOK_SLASH_EQ, TOK_STAR,
    TOK_STAR_EQ, TOK_STRING, TOK_TILDE, TOK_UNDERSCORE, TOK_UNKNOWN, Token, fnv1a_32, fnv1a_combine,
};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, SHADER_SCAN, encode_scan_u32, scan_u32_total};

/// Metal shader source for GPU generics & prefix-sum/gather monomorphization.
pub const SHADER_GENERICS: &str = include_str!("shaders/generics.metal");

/// All compute kernel entry points defined in `src/shaders/generics.metal`.
pub const GENERICS_KERNELS: &[&str] = &[
    "mono_brace_depth_deltas",
    "mono_mark_generics",
    "mono_scatter_generic_starts",
    "mono_extract_generic_defs",
    "mono_mark_template_ranges",
    "mono_non_template_flags",
    "mono_compact_initial",
    "mono_discover_and_mark_sites",
    "mono_enqueue_impls",
    "mono_actions_to_keep",
    "mono_compact_rewritten",
    "mono_calc_inst_sizes",
    "mono_expand_insts",
];

// --- Constants mirrored 1:1 with `src/shaders/generics.metal` ---

pub const MONO_MAX_TPARAMS: usize = 4;
pub const MONO_INVALID_U32: u32 = 0xFFFF_FFFF;

pub const GEN_KIND_FN: u32 = 0;
pub const GEN_KIND_STRUCT: u32 = 1;
pub const GEN_KIND_ENUM: u32 = 2;
pub const GEN_KIND_IMPL: u32 = 3;

pub const MONO_ACT_KEEP: u32 = 0;
pub const MONO_ACT_DROP: u32 = 1;
pub const MONO_ACT_RENAME: u32 = 2;
pub const MONO_ACT_SPLIT_SHR: u32 = 3;

const MONO_SALT_DEF: u32 = 0x5A5A_5A5A;
const MONO_SALT_IMPL: u32 = 0xA5A5_A5A5;

/// Maximum GPU fixpoint iterations before diagnosing infinite polymorphic recursion.
pub const MAX_MONO_ITERATIONS: usize = 32;

// --- Flat `#[repr(C)]` GPU structs mirrored 1:1 with `src/shaders/generics.metal` ---

/// 64-byte flat GPU descriptor for a top-level generic `fn`/`struct`/`enum`/`impl` definition.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenericDef {
    pub start_tok: u32,
    pub end_tok: u32,
    pub name_tok: u32,
    pub name_hash: u32,
    pub lt_tok: u32,
    pub gt_tok: u32,
    pub where_start: u32,
    pub where_end: u32,
    pub def_kind: u32,
    pub param_count: u32,
    pub owner_lt_tok: u32,
    pub owner_gt_tok: u32,
    pub param_hashes: [u32; 4],
}

/// 64-byte flat GPU record for a deduplicated concrete generic instantiation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstantiationRecord {
    pub generic_id: u32,
    pub mangled_hash: u32,
    pub arg_count: u32,
    pub iter_discovered: u32,
    pub arg_hashes: [u32; 4],
    pub arg_tok_offsets: [u32; 4],
    pub arg_tok_lens: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct MonoDiscoverParams {
    num_tokens: u32,
    gen_sym_mask: u32,
    inst_ht_mask: u32,
    max_insts: u32,
    iter_num: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct MonoImplParams {
    prev_insts: u32,
    new_insts: u32,
    num_generic_defs: u32,
    inst_ht_mask: u32,
    max_insts: u32,
    iter_num: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct MonoExpandParams {
    prev_insts: u32,
    new_insts: u32,
    compacted_len: u32,
    expanded_tok_count: u32,
}

/// Compile-time layout assertions guaranteeing exact parity with MSL structs.
const _: () = {
    assert!(std::mem::size_of::<Token>() == 16);
    assert!(std::mem::size_of::<GenericDef>() == 64);
    assert!(std::mem::align_of::<GenericDef>() == 4);
    assert!(std::mem::size_of::<InstantiationRecord>() == 64);
    assert!(std::mem::align_of::<InstantiationRecord>() == 4);
    assert!(std::mem::size_of::<MonoDiscoverParams>() == 32);
    assert!(std::mem::size_of::<MonoImplParams>() == 32);
    assert!(std::mem::size_of::<MonoExpandParams>() == 16);
};

// --- Deterministic mangling helpers (bit-identical to `generics.metal`) ---

/// Compute the deterministic mangled FNV-1a hash for a generic item specialized with `arg_hashes`.
#[inline]
pub fn mangle_hash(base_hash: u32, arg_hashes: &[u32]) -> u32 {
    let mut h = base_hash;
    for &ah in arg_hashes {
        h = fnv1a_combine(h, ah);
    }
    h
}

/// Compute both the deterministic mangled hash and human-readable name (e.g. `"id__i64"`).
pub fn mangle_name(base: &str, args: &[&str]) -> (u32, String) {
    let mut h = fnv1a_32(base.as_bytes());
    let mut name = String::from(base);
    for &arg in args {
        h = fnv1a_combine(h, fnv1a_32(arg.as_bytes()));
        name.push_str("__");
        name.push_str(arg);
    }
    (h, name)
}

/// Compute the lock-free GPU instantiation dedup key (distinct between `struct`/`fn`/`enum` and `impl`).
#[inline]
pub fn compute_dedup_key(mangled_hash: u32, generic_id: u32, is_impl: bool) -> u32 {
    let salt = if is_impl { MONO_SALT_IMPL } else { MONO_SALT_DEF };
    fnv1a_combine(mangled_hash, generic_id.wrapping_add(1) ^ salt)
}

// --- Public GPU Monomorphizer API ---

/// Output of GPU token-level monomorphization.
pub struct MonomorphizedTokens {
    pub tokens: GpuBuffer<Token>,
    pub tok_hi32: GpuBuffer<u32>,
    pub num_tokens: usize,
    pub num_generic_defs: usize,
    pub num_instantiations: usize,
    pub iterations: usize,
    pub gpu_ms: f64,
    pub mangled_names: HashMap<u32, String>,
}

/// Standalone Apple Metal GPU token-level monomorphizer.
pub struct GpuMonomorphizer {
    ctx: MetalContext,
}

impl GpuMonomorphizer {
    /// Compile `common.metal`, `scan.metal`, and `generics.metal` into a standalone `MetalContext`.
    pub fn new() -> Result<Self, String> {
        let mut kernels = Vec::with_capacity(SCAN_KERNELS.len() + GENERICS_KERNELS.len());
        kernels.extend_from_slice(SCAN_KERNELS);
        kernels.extend_from_slice(GENERICS_KERNELS);

        let ctx = MetalContext::new(
            &[("common.metal", crate::SHADER_COMMON), ("scan.metal", SHADER_SCAN), ("generics.metal", SHADER_GENERICS)],
            &kernels,
        )?;
        Ok(Self { ctx })
    }

    pub fn ctx(&self) -> &MetalContext {
        &self.ctx
    }

    /// Monomorphize a GPU token stream into concrete tokens using this monomorphizer's `MetalContext`.
    ///
    /// If `num_generic_defs == 0`, returns immediately on the fast path with zero fixpoint iterations.
    pub fn monomorphize(
        &self,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
        brace_depth: &GpuBuffer<u32>,
    ) -> Result<MonomorphizedTokens, String> {
        Self::monomorphize_with_ctx(&self.ctx, src, tokens, tok_hi32, brace_depth)
    }

    /// Compute exclusive brace nesting depths for a GPU token buffer using `mono_brace_depth_deltas`
    /// and `encode_scan_u32`.
    pub fn compute_brace_depth(ctx: &MetalContext, tokens: &GpuBuffer<Token>) -> Result<(GpuBuffer<u32>, f64), String> {
        let n = tokens.len();
        if n == 0 {
            return Ok((ctx.alloc_zeroed::<u32>(0)?, 0.0));
        }
        let n_u32 = n as u32;
        let deltas = ctx.alloc_buffer::<u32>(n)?;
        let depth = ctx.alloc_buffer::<u32>(n)?;

        let batch = ctx.begin_batch()?;
        batch.bind_pipeline(ctx.pipeline("mono_brace_depth_deltas"));
        batch.set_buffer(0, tokens);
        batch.set_buffer(1, &deltas);
        batch.set_bytes(2, &n_u32);
        batch.dispatch_threads(n, SCAN_TG_SIZE);

        let _scratch = encode_scan_u32(ctx, &batch, &deltas, &depth, n)?;
        let gpu_ms = batch.commit_and_wait()?;
        Ok((depth, gpu_ms))
    }

    /// Execute the full GPU prefix-sum/gather monomorphization pipeline using any `MetalContext`
    /// that has `SCAN_KERNELS` and `GENERICS_KERNELS` compiled into its library.
    pub fn monomorphize_with_ctx(
        ctx: &MetalContext,
        src: &[u8],
        tokens: &GpuBuffer<Token>,
        tok_hi32: &GpuBuffer<u32>,
        brace_depth: &GpuBuffer<u32>,
    ) -> Result<MonomorphizedTokens, String> {
        let num_tokens = tokens.len();
        if num_tokens != tok_hi32.len() || num_tokens != brace_depth.len() {
            return Err(format!(
                "monomorphizer buffer length mismatch: tokens={}, tok_hi32={}, brace_depth={}",
                num_tokens,
                tok_hi32.len(),
                brace_depth.len()
            ));
        }

        if num_tokens == 0 {
            return Ok(MonomorphizedTokens {
                tokens: ctx.alloc_zeroed::<Token>(0)?,
                tok_hi32: ctx.alloc_zeroed::<u32>(0)?,
                num_tokens: 0,
                num_generic_defs: 0,
                num_instantiations: 0,
                iterations: 0,
                gpu_ms: 0.0,
                mangled_names: HashMap::new(),
            });
        }

        let mut total_gpu_ms = 0.0;
        let num_tokens_u32 = num_tokens as u32;

        // --- Pass M1A: Mark top-level generic definitions + exclusive scan ---
        let gen_flags = ctx.alloc_buffer::<u32>(num_tokens)?;
        let gen_indices = ctx.alloc_buffer::<u32>(num_tokens)?;

        let batch_1a = ctx.begin_batch()?;
        batch_1a.bind_pipeline(ctx.pipeline("mono_mark_generics"));
        batch_1a.set_buffer(0, tokens);
        batch_1a.set_buffer(1, brace_depth);
        batch_1a.set_buffer(2, &gen_flags);
        batch_1a.set_bytes(3, &num_tokens_u32);
        batch_1a.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let gen_scan = encode_scan_u32(ctx, &batch_1a, &gen_flags, &gen_indices, num_tokens)?;
        total_gpu_ms += batch_1a.commit_and_wait()?;

        let num_generic_defs = scan_u32_total(&gen_scan) as usize;

        // Fast path: zero generic definitions -> pass-through copy in unified memory (<0.1 ms).
        if num_generic_defs == 0 {
            let out_tokens = ctx.upload_slice(tokens.as_slice())?;
            let out_hi32 = ctx.upload_slice(tok_hi32.as_slice())?;
            return Ok(MonomorphizedTokens {
                tokens: out_tokens,
                tok_hi32: out_hi32,
                num_tokens,
                num_generic_defs: 0,
                num_instantiations: 0,
                iterations: 0,
                gpu_ms: total_gpu_ms,
                mangled_names: HashMap::new(),
            });
        }

        // --- Pass M1B..M1E: Extract generic defs, build lock-free symbol table, mask templates ---
        let num_generic_defs_u32 = num_generic_defs as u32;
        let gen_sym_cap = (num_generic_defs * 4).next_power_of_two().max(64);
        let gen_sym_mask = (gen_sym_cap - 1) as u32;

        let gen_kw_toks = ctx.alloc_buffer::<u32>(num_generic_defs)?;
        let generic_defs = ctx.alloc_buffer::<GenericDef>(num_generic_defs)?;
        let gen_sym_hashes = ctx.alloc_zeroed::<u32>(gen_sym_cap)?;
        let gen_sym_ids = ctx.alloc_zeroed::<u32>(gen_sym_cap)?;
        let meta_counters = ctx.alloc_zeroed::<u32>(4)?; // [0]=num_impl_defs, [1]=error_code
        let template_diff = ctx.alloc_zeroed::<u32>(num_tokens)?;
        let template_depth = ctx.alloc_buffer::<u32>(num_tokens)?;
        let non_tmpl_flags = ctx.alloc_buffer::<u32>(num_tokens)?;
        let non_tmpl_offsets = ctx.alloc_buffer::<u32>(num_tokens)?;

        let batch_1b = ctx.begin_batch()?;

        batch_1b.bind_pipeline(ctx.pipeline("mono_scatter_generic_starts"));
        batch_1b.set_buffer(0, &gen_flags);
        batch_1b.set_buffer(1, &gen_indices);
        batch_1b.set_buffer(2, &gen_kw_toks);
        batch_1b.set_bytes(3, &num_tokens_u32);
        batch_1b.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        batch_1b.bind_pipeline(ctx.pipeline("mono_extract_generic_defs"));
        batch_1b.set_buffer(0, tokens);
        batch_1b.set_buffer(1, brace_depth);
        batch_1b.set_buffer(2, &gen_kw_toks);
        batch_1b.set_buffer(3, &generic_defs);
        batch_1b.set_buffer(4, &gen_sym_hashes);
        batch_1b.set_buffer(5, &gen_sym_ids);
        batch_1b.set_buffer(6, &meta_counters);
        batch_1b.set_bytes(7, &num_tokens_u32);
        batch_1b.set_bytes(8, &num_generic_defs_u32);
        batch_1b.set_bytes(9, &gen_sym_mask);
        batch_1b.dispatch_threads(num_generic_defs, SCAN_TG_SIZE);

        batch_1b.bind_pipeline(ctx.pipeline("mono_mark_template_ranges"));
        batch_1b.set_buffer(0, &generic_defs);
        batch_1b.set_buffer(1, &template_diff);
        batch_1b.set_bytes(2, &num_generic_defs_u32);
        batch_1b.set_bytes(3, &num_tokens_u32);
        batch_1b.dispatch_threads(num_generic_defs, SCAN_TG_SIZE);

        let _tmpl_depth_scan = encode_scan_u32(ctx, &batch_1b, &template_diff, &template_depth, num_tokens)?;

        batch_1b.bind_pipeline(ctx.pipeline("mono_non_template_flags"));
        batch_1b.set_buffer(0, &template_depth);
        batch_1b.set_buffer(1, &template_diff);
        batch_1b.set_buffer(2, &non_tmpl_flags);
        batch_1b.set_bytes(3, &num_tokens_u32);
        batch_1b.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        let non_tmpl_scan = encode_scan_u32(ctx, &batch_1b, &non_tmpl_flags, &non_tmpl_offsets, num_tokens)?;
        total_gpu_ms += batch_1b.commit_and_wait()?;

        let meta_slice = meta_counters.as_slice();
        let num_impl_defs = meta_slice[0] as usize;
        let def_err_code = meta_slice[1];
        if def_err_code != ERR_NONE {
            return Err(format!(
                "GPU monomorphizer failed parsing generic definition (error code {}; max {} type params supported)",
                def_err_code, MONO_MAX_TPARAMS
            ));
        }

        let init_concrete_len = scan_u32_total(&non_tmpl_scan) as usize;
        if init_concrete_len == 0 {
            // Only generic templates existed; zero concrete callers/types.
            return Ok(MonomorphizedTokens {
                tokens: ctx.alloc_zeroed::<Token>(0)?,
                tok_hi32: ctx.alloc_zeroed::<u32>(0)?,
                num_tokens: 0,
                num_generic_defs,
                num_instantiations: 0,
                iterations: 0,
                gpu_ms: total_gpu_ms,
                mangled_names: HashMap::new(),
            });
        }

        // --- Allocate persistent lock-free GPU instantiation dedup hash table ---
        let max_insts = (num_tokens / 2).clamp(1024, 65_536);
        let inst_ht_cap = (max_insts * 4).next_power_of_two();
        let inst_ht_mask = (inst_ht_cap - 1) as u32;

        let inst_ht_keys = ctx.alloc_zeroed::<u32>(inst_ht_cap)?;
        let inst_ht_ids = ctx.alloc_zeroed::<u32>(inst_ht_cap)?;
        let insts_buf = ctx.alloc_zeroed::<InstantiationRecord>(max_insts)?;
        let inst_counter_buf = ctx.alloc_zeroed::<u32>(1)?;
        let mut sites_rewritten_buf = ctx.alloc_zeroed::<u32>(1)?;

        // --- Pass M1F + Iteration 1 Discovery fused in ONE batch ---
        let mut cur_len = init_concrete_len;
        let mut cur_tokens = ctx.alloc_buffer::<Token>(cur_len)?;
        let mut cur_tok_hi32 = ctx.alloc_buffer::<u32>(cur_len)?;
        let mut tok_actions = ctx.alloc_zeroed::<u32>(cur_len)?;
        let mut tok_new_hashes = ctx.alloc_buffer::<u32>(cur_len)?;
        let keep_flags_1 = ctx.alloc_buffer::<u32>(cur_len)?;
        let mut keep_offsets = ctx.alloc_buffer::<u32>(cur_len)?;

        let disc_params_1 = MonoDiscoverParams {
            num_tokens: cur_len as u32,
            gen_sym_mask,
            inst_ht_mask,
            max_insts: max_insts as u32,
            iter_num: 1,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let cur_len_u32 = cur_len as u32;

        let batch_1c = ctx.begin_batch()?;

        batch_1c.bind_pipeline(ctx.pipeline("mono_compact_initial"));
        batch_1c.set_buffer(0, tokens);
        batch_1c.set_buffer(1, tok_hi32);
        batch_1c.set_buffer(2, &non_tmpl_flags);
        batch_1c.set_buffer(3, &non_tmpl_offsets);
        batch_1c.set_buffer(4, &cur_tokens);
        batch_1c.set_buffer(5, &cur_tok_hi32);
        batch_1c.set_bytes(6, &num_tokens_u32);
        batch_1c.dispatch_threads(num_tokens, SCAN_TG_SIZE);

        batch_1c.bind_pipeline(ctx.pipeline("mono_discover_and_mark_sites"));
        batch_1c.set_buffer(0, &cur_tokens);
        batch_1c.set_buffer(1, &generic_defs);
        batch_1c.set_buffer(2, &gen_sym_hashes);
        batch_1c.set_buffer(3, &gen_sym_ids);
        batch_1c.set_buffer(4, &inst_ht_keys);
        batch_1c.set_buffer(5, &inst_ht_ids);
        batch_1c.set_buffer(6, &insts_buf);
        batch_1c.set_buffer(7, &inst_counter_buf);
        batch_1c.set_buffer(8, &tok_actions);
        batch_1c.set_buffer(9, &tok_new_hashes);
        batch_1c.set_buffer(10, &sites_rewritten_buf);
        batch_1c.set_bytes(11, &disc_params_1);
        batch_1c.dispatch_threads(cur_len, SCAN_TG_SIZE);

        batch_1c.bind_pipeline(ctx.pipeline("mono_actions_to_keep"));
        batch_1c.set_buffer(0, &tok_actions);
        batch_1c.set_buffer(1, &keep_flags_1);
        batch_1c.set_bytes(2, &cur_len_u32);
        batch_1c.dispatch_threads(cur_len, SCAN_TG_SIZE);

        let keep_scan_1 = encode_scan_u32(ctx, &batch_1c, &keep_flags_1, &keep_offsets, cur_len)?;
        total_gpu_ms += batch_1c.commit_and_wait()?;

        let mut compacted_len = scan_u32_total(&keep_scan_1) as usize;
        let mut sites_rewritten = sites_rewritten_buf.as_slice()[0] as usize;
        let mut total_insts = inst_counter_buf.as_slice()[0] as usize;
        let mut prev_insts = 0usize;
        let mut iterations = 0usize;

        if total_insts > max_insts {
            return Err(format!(
                "GPU monomorphizer instantiation table overflow ({} > max {})",
                total_insts, max_insts
            ));
        }

        // --- Iterative GPU Fixpoint Loop: Rewrite + Parallel Gather Expand + Next Discovery ---
        for iter in 1..=MAX_MONO_ITERATIONS {
            let mut new_insts = total_insts.saturating_sub(prev_insts);
            if sites_rewritten == 0 && new_insts == 0 {
                break;
            }

            // If generic `impl<T> Type<T>` blocks exist and new struct/enum insts were found, enqueue them.
            if num_impl_defs > 0 && new_insts > 0 {
                let impl_params = MonoImplParams {
                    prev_insts: prev_insts as u32,
                    new_insts: new_insts as u32,
                    num_generic_defs: num_generic_defs_u32,
                    inst_ht_mask,
                    max_insts: max_insts as u32,
                    iter_num: iter as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                let batch_impl = ctx.begin_batch()?;
                batch_impl.bind_pipeline(ctx.pipeline("mono_enqueue_impls"));
                batch_impl.set_buffer(0, &generic_defs);
                batch_impl.set_buffer(1, &inst_ht_keys);
                batch_impl.set_buffer(2, &inst_ht_ids);
                batch_impl.set_buffer(3, &insts_buf);
                batch_impl.set_buffer(4, &inst_counter_buf);
                batch_impl.set_bytes(5, &impl_params);
                batch_impl.dispatch_threads(new_insts, SCAN_TG_SIZE);
                total_gpu_ms += batch_impl.commit_and_wait()?;

                total_insts = inst_counter_buf.as_slice()[0] as usize;
                if total_insts > max_insts {
                    return Err(format!(
                        "GPU monomorphizer instantiation table overflow after impl enqueue ({} > max {})",
                        total_insts, max_insts
                    ));
                }
                new_insts = total_insts.saturating_sub(prev_insts);
            }

            // Pass M4A: Compute specialized token sizes & exclusive prefix sum for `new_insts`.
            let (inst_out_offsets, expanded_tok_count) = if new_insts > 0 {
                let inst_sizes = ctx.alloc_buffer::<u32>(new_insts)?;
                let out_offsets = ctx.alloc_buffer::<u32>(new_insts)?;
                let prev_u32 = prev_insts as u32;
                let new_u32 = new_insts as u32;

                let batch_sz = ctx.begin_batch()?;
                batch_sz.bind_pipeline(ctx.pipeline("mono_calc_inst_sizes"));
                batch_sz.set_buffer(0, &generic_defs);
                batch_sz.set_buffer(1, &insts_buf);
                batch_sz.set_buffer(2, &inst_sizes);
                batch_sz.set_bytes(3, &prev_u32);
                batch_sz.set_bytes(4, &new_u32);
                batch_sz.dispatch_threads(new_insts, SCAN_TG_SIZE);

                let sz_scan = encode_scan_u32(ctx, &batch_sz, &inst_sizes, &out_offsets, new_insts)?;
                total_gpu_ms += batch_sz.commit_and_wait()?;
                let exp_count = scan_u32_total(&sz_scan) as usize;
                (Some(out_offsets), exp_count)
            } else {
                (None, 0usize)
            };

            let next_len = compacted_len + expanded_tok_count;
            let next_tokens = ctx.alloc_buffer::<Token>(next_len)?;
            let next_tok_hi32 = ctx.alloc_buffer::<u32>(next_len)?;
            let next_tok_actions = ctx.alloc_zeroed::<u32>(next_len)?;
            let next_tok_new_hashes = ctx.alloc_buffer::<u32>(next_len)?;
            let next_keep_flags = ctx.alloc_buffer::<u32>(next_len)?;
            let next_keep_offsets = ctx.alloc_buffer::<u32>(next_len)?;
            sites_rewritten_buf.as_mut_slice()[0] = 0;

            let cur_len_u32 = cur_len as u32;
            let next_len_u32 = next_len as u32;

            // Fused Pass M3B (Compact Rewritten) + Pass M4B (Parallel Gather Expand) + Next Discovery!
            let batch_step = ctx.begin_batch()?;

            if cur_len > 0 {
                batch_step.bind_pipeline(ctx.pipeline("mono_compact_rewritten"));
                batch_step.set_buffer(0, &cur_tokens);
                batch_step.set_buffer(1, &cur_tok_hi32);
                batch_step.set_buffer(2, &tok_actions);
                batch_step.set_buffer(3, &tok_new_hashes);
                batch_step.set_buffer(4, &keep_offsets);
                batch_step.set_buffer(5, &next_tokens);
                batch_step.set_buffer(6, &next_tok_hi32);
                batch_step.set_bytes(7, &cur_len_u32);
                batch_step.dispatch_threads(cur_len, SCAN_TG_SIZE);
            }

            if expanded_tok_count > 0 {
                if let Some(ref offsets_buf) = inst_out_offsets {
                    let expand_params = MonoExpandParams {
                        prev_insts: prev_insts as u32,
                        new_insts: new_insts as u32,
                        compacted_len: compacted_len as u32,
                        expanded_tok_count: expanded_tok_count as u32,
                    };
                    batch_step.bind_pipeline(ctx.pipeline("mono_expand_insts"));
                    batch_step.set_buffer(0, tokens);
                    batch_step.set_buffer(1, tok_hi32);
                    batch_step.set_buffer(2, &generic_defs);
                    batch_step.set_buffer(3, &insts_buf);
                    batch_step.set_buffer(4, offsets_buf);
                    batch_step.set_buffer(5, &next_tokens);
                    batch_step.set_buffer(6, &next_tok_hi32);
                    batch_step.set_bytes(7, &expand_params);
                    batch_step.dispatch_threads(expanded_tok_count, SCAN_TG_SIZE);
                }
            }

            let next_keep_scan = if next_len > 0 {
                let next_disc_params = MonoDiscoverParams {
                    num_tokens: next_len_u32,
                    gen_sym_mask,
                    inst_ht_mask,
                    max_insts: max_insts as u32,
                    iter_num: (iter + 1) as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                batch_step.bind_pipeline(ctx.pipeline("mono_discover_and_mark_sites"));
                batch_step.set_buffer(0, &next_tokens);
                batch_step.set_buffer(1, &generic_defs);
                batch_step.set_buffer(2, &gen_sym_hashes);
                batch_step.set_buffer(3, &gen_sym_ids);
                batch_step.set_buffer(4, &inst_ht_keys);
                batch_step.set_buffer(5, &inst_ht_ids);
                batch_step.set_buffer(6, &insts_buf);
                batch_step.set_buffer(7, &inst_counter_buf);
                batch_step.set_buffer(8, &next_tok_actions);
                batch_step.set_buffer(9, &next_tok_new_hashes);
                batch_step.set_buffer(10, &sites_rewritten_buf);
                batch_step.set_bytes(11, &next_disc_params);
                batch_step.dispatch_threads(next_len, SCAN_TG_SIZE);

                batch_step.bind_pipeline(ctx.pipeline("mono_actions_to_keep"));
                batch_step.set_buffer(0, &next_tok_actions);
                batch_step.set_buffer(1, &next_keep_flags);
                batch_step.set_bytes(2, &next_len_u32);
                batch_step.dispatch_threads(next_len, SCAN_TG_SIZE);

                Some(encode_scan_u32(ctx, &batch_step, &next_keep_flags, &next_keep_offsets, next_len)?)
            } else {
                None
            };

            total_gpu_ms += batch_step.commit_and_wait()?;

            prev_insts = total_insts;
            iterations = iter;
            cur_tokens = next_tokens;
            cur_tok_hi32 = next_tok_hi32;
            cur_len = next_len;
            tok_actions = next_tok_actions;
            tok_new_hashes = next_tok_new_hashes;
            keep_offsets = next_keep_offsets;

            compacted_len = next_keep_scan.as_ref().map(scan_u32_total).unwrap_or(0) as usize;
            sites_rewritten = sites_rewritten_buf.as_slice()[0] as usize;
            total_insts = inst_counter_buf.as_slice()[0] as usize;

            if total_insts > max_insts {
                return Err(format!(
                    "GPU monomorphizer instantiation table overflow ({} > max {})",
                    total_insts, max_insts
                ));
            }
        }

        if sites_rewritten != 0 || total_insts > prev_insts {
            return Err(format!(
                "GPU monomorphizer did not converge within {} iterations (possible infinite polymorphic recursion)",
                MAX_MONO_ITERATIONS
            ));
        }

        // Reconstruct human-readable mangled names (e.g. `id__i64`, `Boxed__Boxed__i64`)
        // from unified memory in discovery-iteration order.
        let mangled_names =
            build_mangled_names(src, tokens.as_slice(), generic_defs.as_slice(), &insts_buf.as_slice()[..total_insts]);

        Ok(MonomorphizedTokens {
            tokens: cur_tokens,
            tok_hi32: cur_tok_hi32,
            num_tokens: cur_len,
            num_generic_defs,
            num_instantiations: total_insts,
            iterations,
            gpu_ms: total_gpu_ms,
            mangled_names,
        })
    }
}

// --- Human-readable mangled name reconstruction ---

fn slice_str(src: &[u8], offset: u32, len: u32) -> String {
    let start = (offset as usize).min(src.len());
    let end = start.saturating_add(len as usize).min(src.len());
    String::from_utf8_lossy(&src[start..end]).into_owned()
}

fn build_mangled_names(
    src: &[u8],
    orig_tokens: &[Token],
    generic_defs: &[GenericDef],
    insts: &[InstantiationRecord],
) -> HashMap<u32, String> {
    let mut order: Vec<usize> = (0..insts.len()).collect();
    order.sort_by_key(|&idx| (insts[idx].iter_discovered, idx));

    let mut names: HashMap<u32, String> = HashMap::with_capacity(insts.len());
    for idx in order {
        let rec = insts[idx];
        let gid = rec.generic_id as usize;
        if gid >= generic_defs.len() {
            continue;
        }
        let def = generic_defs[gid];
        let name_idx = def.name_tok as usize;
        if name_idx >= orig_tokens.len() {
            continue;
        }
        let base_tok = orig_tokens[name_idx];
        let mut full = slice_str(src, base_tok.offset, base_tok.len);
        let argc = (rec.arg_count as usize).min(MONO_MAX_TPARAMS);
        for k in 0..argc {
            full.push_str("__");
            if let Some(nested) = names.get(&rec.arg_hashes[k]) {
                full.push_str(nested);
            } else {
                full.push_str(&slice_str(src, rec.arg_tok_offsets[k], rec.arg_tok_lens[k]));
            }
        }
        names.entry(rec.mangled_hash).or_insert(full);
    }
    names
}

// --- Reference CPU Rust Lexer & Reference Monomorphizer (for differential GPU & unit tests) ---

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn classify_kw(word: &[u8]) -> u32 {
    match word {
        b"fn" => TOK_KW_FN,
        b"let" => TOK_KW_LET,
        b"mut" => TOK_KW_MUT,
        b"if" => TOK_KW_IF,
        b"else" => TOK_KW_ELSE,
        b"while" => TOK_KW_WHILE,
        b"loop" => TOK_KW_LOOP,
        b"break" => TOK_KW_BREAK,
        b"continue" => TOK_KW_CONTINUE,
        b"return" => TOK_KW_RETURN,
        b"true" => TOK_KW_TRUE,
        b"false" => TOK_KW_FALSE,
        b"pub" => TOK_KW_PUB,
        b"struct" => TOK_KW_STRUCT,
        b"enum" => TOK_KW_ENUM,
        b"match" => TOK_KW_MATCH,
        b"impl" => TOK_KW_IMPL,
        b"trait" => TOK_KW_TRAIT,
        b"const" => TOK_KW_CONST,
        b"for" => TOK_KW_FOR,
        b"in" => TOK_KW_IN,
        b"as" => TOK_KW_AS,
        b"self" => TOK_KW_SELF_VAL,
        b"Self" => TOK_KW_SELF_TY,
        b"type" => TOK_KW_TYPE,
        b"mod" => TOK_KW_MOD,
        b"use" => TOK_KW_USE,
        b"where" => TOK_KW_WHERE,
        b"ref" => TOK_KW_REF,
        b"_" => TOK_UNDERSCORE,
        _ => TOK_IDENT,
    }
}

/// Complete CPU reference tokenizer matching `bytecode.rs` token kinds, FNV-1a hashes,
/// and exclusive brace nesting depth (used for self-tests and differential verification).
pub fn lex_rust_reference(src: &[u8]) -> (Vec<Token>, Vec<u32>, Vec<u32>) {
    let mut tokens = Vec::new();
    let mut hi32s = Vec::new();
    let n = src.len();
    let mut p = 0usize;

    while p < n {
        let c = src[p];
        if c.is_ascii_whitespace() {
            p += 1;
            continue;
        }
        // Line comment
        if c == b'/' && p + 1 < n && src[p + 1] == b'/' {
            p += 2;
            while p < n && src[p] != b'\n' {
                p += 1;
            }
            continue;
        }
        // Nested block comment
        if c == b'/' && p + 1 < n && src[p + 1] == b'*' {
            p += 2;
            let mut depth = 1u32;
            while p < n && depth > 0 {
                if p + 1 < n && src[p] == b'/' && src[p + 1] == b'*' {
                    depth += 1;
                    p += 2;
                } else if p + 1 < n && src[p] == b'*' && src[p + 1] == b'/' {
                    depth -= 1;
                    p += 2;
                } else {
                    p += 1;
                }
            }
            continue;
        }
        // Byte string literal (`b"..."`)
        if c == b'b' && p + 1 < n && src[p + 1] == b'"' {
            let start = p;
            p += 2;
            while p < n {
                if src[p] == b'\\' && p + 1 < n {
                    p += 2;
                } else if src[p] == b'"' {
                    p += 1;
                    break;
                } else {
                    p += 1;
                }
            }
            tokens.push(Token { kind: TOK_STRING, offset: start as u32, len: (p - start) as u32, data: 0 });
            hi32s.push(1);
            continue;
        }
        // Byte char literal (`b'x'`, `b'\n'`)
        if c == b'b' && p + 1 < n && src[p + 1] == b'\'' {
            if p + 3 < n && src[p + 2] != b'\\' && src[p + 3] == b'\'' {
                let ch = src[p + 2] as u32;
                tokens.push(Token { kind: TOK_CHAR, offset: p as u32, len: 4, data: ch });
                hi32s.push(1);
                p += 4;
                continue;
            } else if p + 4 < n && src[p + 2] == b'\\' && src[p + 4] == b'\'' {
                let ch = src[p + 3] as u32;
                tokens.push(Token { kind: TOK_CHAR, offset: p as u32, len: 5, data: ch });
                hi32s.push(1);
                p += 5;
                continue;
            }
        }
        // String literal
        if c == b'"' {
            let start = p;
            p += 1;
            while p < n {
                if src[p] == b'\\' && p + 1 < n {
                    p += 2;
                } else if src[p] == b'"' {
                    p += 1;
                    break;
                } else {
                    p += 1;
                }
            }
            tokens.push(Token { kind: TOK_STRING, offset: start as u32, len: (p - start) as u32, data: 0 });
            hi32s.push(0);
            continue;
        }
        // Char literal vs lifetime tick `'`
        if c == b'\'' {
            if p + 2 < n && src[p + 1] != b'\\' && src[p + 2] == b'\'' {
                let ch = src[p + 1] as u32;
                tokens.push(Token { kind: TOK_CHAR, offset: p as u32, len: 3, data: ch });
                hi32s.push(0);
                p += 3;
            } else if p + 3 < n && src[p + 1] == b'\\' && src[p + 3] == b'\'' {
                let ch = src[p + 2] as u32;
                tokens.push(Token { kind: TOK_CHAR, offset: p as u32, len: 4, data: ch });
                hi32s.push(0);
                p += 4;
            } else {
                tokens.push(Token { kind: TOK_APOSTROPHE, offset: p as u32, len: 1, data: 0 });
                hi32s.push(0);
                p += 1;
            }
            continue;
        }
        // Identifier or keyword
        if is_ident_start(c) {
            let start = p;
            p += 1;
            while p < n && is_ident_cont(src[p]) {
                p += 1;
            }
            let word = &src[start..p];
            let kind = classify_kw(word);
            let data = if kind == TOK_IDENT { fnv1a_32(word) } else { 0 };
            tokens.push(Token { kind, offset: start as u32, len: (p - start) as u32, data });
            hi32s.push(0);
            continue;
        }
        // Integer literal
        if c.is_ascii_digit() {
            let start = p;
            while p < n && (src[p].is_ascii_alphanumeric() || src[p] == b'_') {
                p += 1;
            }
            let slice = &src[start..p];
            let (base, mut idx) = if slice.len() >= 2 && slice[0] == b'0' {
                match slice[1] {
                    b'x' | b'X' => (16u64, 2usize),
                    b'b' | b'B' => (2u64, 2usize),
                    b'o' | b'O' => (8u64, 2usize),
                    _ => (10u64, 0usize),
                }
            } else {
                (10u64, 0usize)
            };
            let mut val = 0u64;
            while idx < slice.len() {
                let b = slice[idx];
                idx += 1;
                if b == b'_' {
                    continue;
                }
                let d = match b {
                    b'0'..=b'9' => (b - b'0') as u64,
                    b'a'..=b'f' if base == 16 => (b - b'a' + 10) as u64,
                    b'A'..=b'F' if base == 16 => (b - b'A' + 10) as u64,
                    _ => break,
                };
                if d >= base {
                    break;
                }
                val = val.wrapping_mul(base).wrapping_add(d);
            }
            tokens.push(Token {
                kind: TOK_INT,
                offset: start as u32,
                len: (p - start) as u32,
                data: (val & 0xFFFF_FFFF) as u32,
            });
            hi32s.push((val >> 32) as u32);
            continue;
        }

        // Multi-char & single-char operators / punctuation
        let c1 = if p + 1 < n { src[p + 1] } else { 0 };
        let c2 = if p + 2 < n { src[p + 2] } else { 0 };
        let (kind, len) = match (c, c1, c2) {
            (b'<', b'<', b'=') => (TOK_SHL_EQ, 3),
            (b'>', b'>', b'=') => (TOK_SHR_EQ, 3),
            (b'.', b'.', b'=') => (TOK_DOT_DOT_EQ, 3),
            (b':', b':', _) => (TOK_COLON_COLON, 2),
            (b'-', b'>', _) => (TOK_ARROW, 2),
            (b'=', b'>', _) => (TOK_FAT_ARROW, 2),
            (b'.', b'.', _) => (TOK_DOT_DOT, 2),
            (b'<', b'<', _) => (TOK_SHL, 2),
            (b'>', b'>', _) => (TOK_SHR, 2),
            (b'<', b'=', _) => (TOK_LE, 2),
            (b'>', b'=', _) => (TOK_GE, 2),
            (b'=', b'=', _) => (TOK_EQ_EQ, 2),
            (b'!', b'=', _) => (TOK_BANG_EQ, 2),
            (b'&', b'&', _) => (TOK_AMP_AMP, 2),
            (b'|', b'|', _) => (TOK_PIPE_PIPE, 2),
            (b'+', b'=', _) => (TOK_PLUS_EQ, 2),
            (b'-', b'=', _) => (TOK_MINUS_EQ, 2),
            (b'*', b'=', _) => (TOK_STAR_EQ, 2),
            (b'/', b'=', _) => (TOK_SLASH_EQ, 2),
            (b'%', b'=', _) => (TOK_PERCENT_EQ, 2),
            (b'&', b'=', _) => (TOK_AMP_EQ, 2),
            (b'|', b'=', _) => (TOK_PIPE_EQ, 2),
            (b'^', b'=', _) => (TOK_CARET_EQ, 2),
            (b'(', _, _) => (TOK_LPAREN, 1),
            (b')', _, _) => (TOK_RPAREN, 1),
            (b'{', _, _) => (TOK_LBRACE, 1),
            (b'}', _, _) => (TOK_RBRACE, 1),
            (b'[', _, _) => (TOK_LBRACKET, 1),
            (b']', _, _) => (TOK_RBRACKET, 1),
            (b',', _, _) => (TOK_COMMA, 1),
            (b';', _, _) => (TOK_SEMI, 1),
            (b':', _, _) => (TOK_COLON, 1),
            (b'+', _, _) => (TOK_PLUS, 1),
            (b'-', _, _) => (TOK_MINUS, 1),
            (b'*', _, _) => (TOK_STAR, 1),
            (b'/', _, _) => (TOK_SLASH, 1),
            (b'%', _, _) => (TOK_PERCENT, 1),
            (b'&', _, _) => (TOK_AMP, 1),
            (b'|', _, _) => (TOK_PIPE, 1),
            (b'^', _, _) => (TOK_CARET, 1),
            (b'!', _, _) => (TOK_BANG, 1),
            (b'<', _, _) => (TOK_LT, 1),
            (b'>', _, _) => (TOK_GT, 1),
            (b'=', _, _) => (TOK_EQ, 1),
            (b'.', _, _) => (TOK_DOT, 1),
            (b'?', _, _) => (TOK_QUESTION, 1),
            (b'@', _, _) => (TOK_AT, 1),
            (b'#', _, _) => (TOK_HASH, 1),
            (b'~', _, _) => (TOK_TILDE, 1),
            _ => (TOK_UNKNOWN, 1),
        };
        tokens.push(Token { kind, offset: p as u32, len: len as u32, data: 0 });
        hi32s.push(0);
        p += len;
    }

    // Exclusive brace depth matching `mono_brace_depth_deltas` + `encode_scan_u32`.
    let mut brace_depth = Vec::with_capacity(tokens.len());
    let mut acc = 0u32;
    for tok in &tokens {
        brace_depth.push(acc);
        if tok.kind == TOK_LBRACE {
            acc = acc.wrapping_add(1);
        } else if tok.kind == TOK_RBRACE {
            acc = acc.wrapping_sub(1);
        }
    }

    (tokens, hi32s, brace_depth)
}

/// CPU mirror of `mono_def_skip_layout` for differential testing and unit verification.
fn cpu_def_skip_layout(d: &GenericDef) -> (u32, u32, u32, u32, u32, u32, u32) {
    let raw_len = d.end_tok.saturating_sub(d.start_tok);
    let mut skip0 = 0u32;
    let mut skip1 = 0u32;
    let mut skip2 = 0u32;

    let mut s0_beg = raw_len;
    if d.lt_tok != MONO_INVALID_U32
        && d.gt_tok != MONO_INVALID_U32
        && d.lt_tok >= d.start_tok
        && d.gt_tok >= d.lt_tok
        && d.gt_tok < d.end_tok
    {
        s0_beg = d.lt_tok - d.start_tok;
        skip0 = d.gt_tok - d.lt_tok + 1;
    }
    let s0_end = s0_beg + skip0;

    let mut s1_beg = s0_end;
    if d.owner_lt_tok != MONO_INVALID_U32
        && d.owner_gt_tok != MONO_INVALID_U32
        && d.owner_lt_tok >= d.start_tok
        && d.owner_gt_tok >= d.owner_lt_tok
        && d.owner_gt_tok < d.end_tok
    {
        let cand_beg = d.owner_lt_tok - d.start_tok;
        if cand_beg >= s0_end {
            s1_beg = cand_beg;
            skip1 = d.owner_gt_tok - d.owner_lt_tok + 1;
        }
    }
    let s1_end = s1_beg + skip1;

    let mut s2_beg = raw_len;
    if d.where_start != MONO_INVALID_U32
        && d.where_end != MONO_INVALID_U32
        && d.where_start >= d.start_tok
        && d.where_end > d.where_start
        && d.where_end <= d.end_tok
    {
        let cand_beg = d.where_start - d.start_tok;
        if cand_beg >= s1_end {
            s2_beg = cand_beg;
            skip2 = d.where_end - d.where_start;
        }
    }

    (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2)
}

#[derive(Debug, Clone)]
pub struct CpuMonoResult {
    pub tokens: Vec<Token>,
    pub tok_hi32: Vec<u32>,
    pub num_generic_defs: usize,
    pub num_instantiations: usize,
    pub iterations: usize,
    pub mangled_names: HashMap<u32, String>,
}

/// Exact CPU reference simulator of every GPU pass in `src/shaders/generics.metal`.
pub fn cpu_reference_monomorphize(
    src: &[u8],
    orig_tokens: &[Token],
    orig_tok_hi32: &[u32],
    brace_depth: &[u32],
) -> Result<CpuMonoResult, String> {
    let n = orig_tokens.len();
    if n == 0 {
        return Ok(CpuMonoResult {
            tokens: Vec::new(),
            tok_hi32: Vec::new(),
            num_generic_defs: 0,
            num_instantiations: 0,
            iterations: 0,
            mangled_names: HashMap::new(),
        });
    }

    // Pass M1A: mono_mark_generics
    let mut gen_kw_toks = Vec::new();
    for i in 0..n {
        if brace_depth[i] == 0 {
            let k = orig_tokens[i].kind;
            if (k == TOK_KW_FN || k == TOK_KW_STRUCT || k == TOK_KW_ENUM)
                && i + 2 < n
                && orig_tokens[i + 1].kind == TOK_IDENT
                && orig_tokens[i + 2].kind == TOK_LT
            {
                gen_kw_toks.push(i as u32);
            } else if k == TOK_KW_IMPL && i + 1 < n && orig_tokens[i + 1].kind == TOK_LT {
                gen_kw_toks.push(i as u32);
            }
        }
    }

    let num_generic_defs = gen_kw_toks.len();
    if num_generic_defs == 0 {
        return Ok(CpuMonoResult {
            tokens: orig_tokens.to_vec(),
            tok_hi32: orig_tok_hi32.to_vec(),
            num_generic_defs: 0,
            num_instantiations: 0,
            iterations: 0,
            mangled_names: HashMap::new(),
        });
    }

    // Pass M1C: mono_extract_generic_defs
    let mut generic_defs = Vec::with_capacity(num_generic_defs);
    let mut gen_sym: HashMap<u32, usize> = HashMap::new();
    let mut num_impl_defs = 0usize;

    for (gid, &kw_tok) in gen_kw_toks.iter().enumerate() {
        let kw = kw_tok as usize;
        let kw_kind = orig_tokens[kw].kind;
        let start_tok = if kw > 0 && orig_tokens[kw - 1].kind == TOK_KW_PUB && brace_depth[kw - 1] == 0 {
            (kw - 1) as u32
        } else {
            kw_tok
        };
        let def_kind = match kw_kind {
            TOK_KW_STRUCT => GEN_KIND_STRUCT,
            TOK_KW_ENUM => GEN_KIND_ENUM,
            TOK_KW_IMPL => GEN_KIND_IMPL,
            _ => GEN_KIND_FN,
        };
        let (mut name_tok, lt_tok) =
            if def_kind == GEN_KIND_IMPL { (kw_tok, kw_tok + 1) } else { (kw_tok + 1, kw_tok + 2) };

        let mut gt_tok = MONO_INVALID_U32;
        let mut param_count = 0usize;
        let mut param_hashes = [0u32; 4];
        let mut angle_depth = 1u32;
        let mut expect_param = true;
        let mut too_many = false;

        for p in (lt_tok as usize + 1)..n {
            let tk = orig_tokens[p].kind;
            if tk == TOK_LT {
                angle_depth += 1;
                expect_param = false;
            } else if tk == TOK_GT {
                angle_depth -= 1;
                if angle_depth == 0 {
                    gt_tok = p as u32;
                    break;
                }
            } else if tk == TOK_SHR {
                if angle_depth <= 2 {
                    gt_tok = p as u32;
                    break;
                }
                angle_depth -= 2;
            } else if angle_depth == 1 {
                if tk == TOK_COMMA {
                    expect_param = true;
                } else if tk == TOK_APOSTROPHE {
                    expect_param = false;
                } else if tk == TOK_IDENT && expect_param {
                    if param_count < MONO_MAX_TPARAMS {
                        param_hashes[param_count] = orig_tokens[p].data;
                        param_count += 1;
                    } else {
                        too_many = true;
                    }
                    expect_param = false;
                } else {
                    expect_param = false;
                }
            }
        }

        if gt_tok == MONO_INVALID_U32 || param_count == 0 || too_many {
            return Err("CPU ref: invalid generic definition".to_string());
        }

        let mut owner_lt_tok = MONO_INVALID_U32;
        let mut owner_gt_tok = MONO_INVALID_U32;
        let mut scan_start = gt_tok as usize + 1;

        if def_kind == GEN_KIND_IMPL {
            if scan_start < n && orig_tokens[scan_start].kind == TOK_IDENT {
                let mut p = scan_start + 1;
                if p < n && orig_tokens[p].kind == TOK_LT {
                    let mut td = 1u32;
                    for q in (p + 1)..n {
                        let tk = orig_tokens[q].kind;
                        if tk == TOK_LT {
                            td += 1;
                        } else if tk == TOK_GT {
                            td -= 1;
                            if td == 0 {
                                p = q + 1;
                                break;
                            }
                        } else if tk == TOK_SHR {
                            if td <= 2 {
                                p = q + 1;
                                break;
                            }
                            td -= 2;
                        }
                    }
                }
                if p < n && orig_tokens[p].kind == TOK_KW_FOR {
                    scan_start = p + 1;
                }
            }
            if scan_start < n && orig_tokens[scan_start].kind == TOK_IDENT {
                name_tok = scan_start as u32;
                scan_start += 1;
                if scan_start < n && orig_tokens[scan_start].kind == TOK_LT {
                    owner_lt_tok = scan_start as u32;
                    let mut od = 1u32;
                    for p in (owner_lt_tok as usize + 1)..n {
                        let tk = orig_tokens[p].kind;
                        if tk == TOK_LT {
                            od += 1;
                        } else if tk == TOK_GT {
                            od -= 1;
                            if od == 0 {
                                owner_gt_tok = p as u32;
                                scan_start = p + 1;
                                break;
                            }
                        } else if tk == TOK_SHR {
                            if od <= 2 {
                                owner_gt_tok = p as u32;
                                scan_start = p + 1;
                                break;
                            }
                            od -= 2;
                        }
                    }
                }
            }
        }

        let name_hash = if (name_tok as usize) < n && orig_tokens[name_tok as usize].kind == TOK_IDENT {
            orig_tokens[name_tok as usize].data
        } else {
            0
        };

        let mut where_start = MONO_INVALID_U32;
        let mut where_end = MONO_INVALID_U32;
        let mut body_tok = MONO_INVALID_U32;
        let mut end_tok = n as u32;
        let mut ended_with_semi = false;
        let mut paren_depth = 0u32;
        let mut bracket_depth = 0u32;

        for p in scan_start..n {
            if brace_depth[p] != 0 {
                continue;
            }
            let tk = orig_tokens[p].kind;
            if tk == TOK_LPAREN {
                paren_depth += 1;
                continue;
            } else if tk == TOK_RPAREN {
                paren_depth = paren_depth.saturating_sub(1);
                continue;
            } else if tk == TOK_LBRACKET {
                bracket_depth += 1;
                continue;
            } else if tk == TOK_RBRACKET {
                bracket_depth = bracket_depth.saturating_sub(1);
                continue;
            }
            if paren_depth != 0 || bracket_depth != 0 {
                continue;
            }
            if tk == TOK_KW_WHERE && where_start == MONO_INVALID_U32 {
                where_start = p as u32;
            } else if tk == TOK_LBRACE {
                body_tok = p as u32;
                if where_start != MONO_INVALID_U32 {
                    where_end = p as u32;
                }
                break;
            } else if tk == TOK_SEMI && def_kind == GEN_KIND_STRUCT {
                if where_start != MONO_INVALID_U32 {
                    where_end = p as u32;
                }
                end_tok = (p + 1) as u32;
                ended_with_semi = true;
                break;
            }
        }

        if !ended_with_semi && body_tok != MONO_INVALID_U32 {
            for q in (body_tok as usize + 1)..n {
                if orig_tokens[q].kind == TOK_RBRACE && brace_depth[q] == 1 {
                    end_tok = (q + 1) as u32;
                    break;
                }
            }
        }

        generic_defs.push(GenericDef {
            start_tok,
            end_tok,
            name_tok,
            name_hash,
            lt_tok,
            gt_tok,
            where_start,
            where_end,
            def_kind,
            param_count: param_count as u32,
            owner_lt_tok,
            owner_gt_tok,
            param_hashes,
        });

        if def_kind == GEN_KIND_IMPL {
            num_impl_defs += 1;
        } else if name_hash != 0 {
            gen_sym.entry(name_hash).or_insert(gid);
        }
    }

    // Pass M1D..M1F: Difference-array template masking + initial compaction.
    let mut diff = vec![0u32; n];
    for d in &generic_defs {
        if d.start_tok < d.end_tok && (d.start_tok as usize) < n {
            diff[d.start_tok as usize] = diff[d.start_tok as usize].wrapping_add(1);
            if (d.end_tok as usize) < n {
                diff[d.end_tok as usize] = diff[d.end_tok as usize].wrapping_sub(1);
            }
        }
    }
    let mut cur_tokens = Vec::new();
    let mut cur_hi32 = Vec::new();
    let mut excl = 0u32;
    for i in 0..n {
        let incl = excl.wrapping_add(diff[i]);
        excl = incl;
        if incl == 0 {
            cur_tokens.push(orig_tokens[i]);
            cur_hi32.push(orig_tok_hi32[i]);
        }
    }

    if cur_tokens.is_empty() {
        return Ok(CpuMonoResult {
            tokens: Vec::new(),
            tok_hi32: Vec::new(),
            num_generic_defs,
            num_instantiations: 0,
            iterations: 0,
            mangled_names: HashMap::new(),
        });
    }

    let mut inst_ht: HashMap<u32, usize> = HashMap::new();
    let mut insts: Vec<InstantiationRecord> = Vec::new();
    let mut prev_insts = 0usize;
    let mut iterations = 0usize;

    let mut converged = false;
    for iter in 1..=(MAX_MONO_ITERATIONS + 1) {
        let clen = cur_tokens.len();
        let mut actions = vec![MONO_ACT_KEEP; clen];
        let mut new_hashes = vec![0u32; clen];
        let mut sites_rewritten = 0usize;

        // Pass M2: mono_discover_and_mark_sites
        for i in 0..clen {
            let tok = cur_tokens[i];
            if tok.kind != TOK_IDENT {
                continue;
            }
            let Some(&gen_id) = gen_sym.get(&tok.data) else {
                continue;
            };
            let def = generic_defs[gen_id];
            if def.param_count == 0 || (def.param_count as usize) > MONO_MAX_TPARAMS {
                continue;
            }

            let mut p = i + 1;
            if p + 1 < clen && cur_tokens[p].kind == TOK_COLON_COLON && cur_tokens[p + 1].kind == TOK_LT {
                p = i + 3;
            } else if def.def_kind != GEN_KIND_FN && p < clen && cur_tokens[p].kind == TOK_LT {
                p = i + 2;
            } else {
                continue;
            }

            let mut arg_hashes = [0u32; 4];
            let mut arg_offsets = [0u32; 4];
            let mut arg_lens = [0u32; 4];
            let mut parsed = 0usize;
            let mut close_tok = MONO_INVALID_U32;
            let mut close_is_shr = false;

            for _ in 0..MONO_MAX_TPARAMS {
                if p >= clen {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
                let atok = cur_tokens[p];
                if atok.kind != TOK_IDENT {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
                arg_hashes[parsed] = atok.data;
                arg_offsets[parsed] = atok.offset;
                arg_lens[parsed] = atok.len;
                parsed += 1;
                p += 1;
                if p >= clen {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
                let sep = cur_tokens[p].kind;
                if sep == TOK_COMMA {
                    p += 1;
                    if p < clen && (cur_tokens[p].kind == TOK_GT || cur_tokens[p].kind == TOK_SHR) {
                        close_tok = p as u32;
                        close_is_shr = cur_tokens[p].kind == TOK_SHR;
                        break;
                    }
                    if parsed >= def.param_count as usize {
                        close_tok = MONO_INVALID_U32;
                        break;
                    }
                } else if sep == TOK_GT {
                    close_tok = p as u32;
                    close_is_shr = false;
                    break;
                } else if sep == TOK_SHR {
                    close_tok = p as u32;
                    close_is_shr = true;
                    break;
                } else {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
            }

            if close_tok == MONO_INVALID_U32 || parsed != def.param_count as usize {
                continue;
            }

            let mangled = mangle_hash(def.name_hash, &arg_hashes[..parsed]);
            let dedup_key = compute_dedup_key(mangled, gen_id as u32, false);
            inst_ht.entry(dedup_key).or_insert_with(|| {
                let id = insts.len();
                insts.push(InstantiationRecord {
                    generic_id: gen_id as u32,
                    mangled_hash: mangled,
                    arg_count: parsed as u32,
                    iter_discovered: iter as u32,
                    arg_hashes,
                    arg_tok_offsets: arg_offsets,
                    arg_tok_lens: arg_lens,
                });
                id
            });

            actions[i] = MONO_ACT_RENAME;
            new_hashes[i] = mangled;
            let drop_end = if close_is_shr { close_tok as usize } else { close_tok as usize + 1 };
            for act in &mut actions[(i + 1)..drop_end] {
                *act = MONO_ACT_DROP;
            }
            if close_is_shr {
                actions[close_tok as usize] = MONO_ACT_SPLIT_SHR;
            }
            sites_rewritten += 1;
        }

        // Pass M2B: enqueue impls
        if num_impl_defs > 0 && insts.len() > prev_insts {
            let snap_end = insts.len();
            for inst_idx in prev_insts..snap_end {
                let rec = insts[inst_idx];
                let def = generic_defs[rec.generic_id as usize];
                if def.def_kind != GEN_KIND_STRUCT && def.def_kind != GEN_KIND_ENUM {
                    continue;
                }
                for (g, cand) in generic_defs.iter().enumerate() {
                    if cand.def_kind == GEN_KIND_IMPL
                        && cand.name_hash == def.name_hash
                        && cand.param_count == rec.arg_count
                    {
                        let dedup_key = compute_dedup_key(rec.mangled_hash, g as u32, true);
                        inst_ht.entry(dedup_key).or_insert_with(|| {
                            let id = insts.len();
                            insts.push(InstantiationRecord {
                                generic_id: g as u32,
                                mangled_hash: rec.mangled_hash,
                                arg_count: rec.arg_count,
                                iter_discovered: iter as u32,
                                arg_hashes: rec.arg_hashes,
                                arg_tok_offsets: rec.arg_tok_offsets,
                                arg_tok_lens: rec.arg_tok_lens,
                            });
                            id
                        });
                    }
                }
            }
        }

        let new_insts = insts.len() - prev_insts;
        if sites_rewritten == 0 && new_insts == 0 {
            converged = true;
            break;
        }
        if iter > MAX_MONO_ITERATIONS {
            return Err(format!("CPU ref monomorphizer did not converge within {} iterations", MAX_MONO_ITERATIONS));
        }

        // Pass M3B: compact rewritten tokens
        let mut next_tokens = Vec::new();
        let mut next_hi32 = Vec::new();
        for i in 0..clen {
            let act = actions[i];
            if act == MONO_ACT_DROP {
                continue;
            }
            let mut tok = cur_tokens[i];
            let mut hi32 = cur_hi32[i];
            if act == MONO_ACT_RENAME {
                tok.data = new_hashes[i];
                hi32 = 0;
            } else if act == MONO_ACT_SPLIT_SHR {
                tok.kind = TOK_GT;
                tok.offset += 1;
                tok.len = 1;
                tok.data = 0;
                hi32 = 0;
            }
            next_tokens.push(tok);
            next_hi32.push(hi32);
        }

        // Pass M4: expand newly discovered instantiations via exact O(1) index mapping
        for inst_idx in prev_insts..insts.len() {
            let rec = insts[inst_idx];
            let d = generic_defs[rec.generic_id as usize];
            let (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2) = cpu_def_skip_layout(&d);
            let spec_len = raw_len.saturating_sub(skip0 + skip1 + skip2);

            for out_idx in 0..spec_len {
                let mut rel = out_idx;
                if rel >= s0_beg {
                    rel += skip0;
                }
                if rel >= s1_beg {
                    rel += skip1;
                }
                if rel >= s2_beg {
                    rel += skip2;
                }
                let src_tok = (d.start_tok + rel) as usize;
                let mut tok = orig_tokens[src_tok];
                let mut hi32 = orig_tok_hi32[src_tok];

                if src_tok as u32 == d.name_tok {
                    tok.data = rec.mangled_hash;
                    hi32 = 0;
                } else if tok.kind == TOK_IDENT {
                    let after_dot = src_tok > d.start_tok as usize && orig_tokens[src_tok - 1].kind == TOK_DOT;
                    if !after_dot {
                        for k in 0..(d.param_count as usize) {
                            if tok.data == d.param_hashes[k] {
                                tok.kind = TOK_IDENT;
                                tok.offset = rec.arg_tok_offsets[k];
                                tok.len = rec.arg_tok_lens[k];
                                tok.data = rec.arg_hashes[k];
                                hi32 = 0;
                                break;
                            }
                        }
                    }
                }
                next_tokens.push(tok);
                next_hi32.push(hi32);
            }
        }

        cur_tokens = next_tokens;
        cur_hi32 = next_hi32;
        prev_insts = insts.len();
        iterations = iter;
    }

    if !converged {
        return Err(format!("CPU ref monomorphizer did not converge within {} iterations", MAX_MONO_ITERATIONS));
    }

    let mangled_names = build_mangled_names(src, orig_tokens, &generic_defs, &insts);

    Ok(CpuMonoResult {
        tokens: cur_tokens,
        tok_hi32: cur_hi32,
        num_generic_defs,
        num_instantiations: insts.len(),
        iterations,
        mangled_names,
    })
}

// --- End-to-End GPU Monomorphizer Test Suite ---

fn verify_gpu_case(
    mono: &GpuMonomorphizer,
    label: &str,
    src_str: &str,
    expected_defs: usize,
    expected_insts: usize,
    expected_names: &[&str],
) -> Result<(), String> {
    let src = src_str.as_bytes();
    let (toks, hi32, _cpu_depth) = lex_rust_reference(src);
    let tokens_buf = mono.ctx().upload_slice(&toks)?;
    let hi32_buf = mono.ctx().upload_slice(&hi32)?;
    let (depth_buf, _depth_ms) = GpuMonomorphizer::compute_brace_depth(mono.ctx(), &tokens_buf)?;

    let gpu_out = mono.monomorphize(src, &tokens_buf, &hi32_buf, &depth_buf)?;
    let cpu_out = cpu_reference_monomorphize(src, &toks, &hi32, depth_buf.as_slice())?;

    if gpu_out.num_generic_defs != expected_defs {
        return Err(format!("[{}] expected {} generic defs, got {}", label, expected_defs, gpu_out.num_generic_defs));
    }
    if gpu_out.num_instantiations != expected_insts {
        return Err(format!(
            "[{}] expected {} instantiations, got {}",
            label, expected_insts, gpu_out.num_instantiations
        ));
    }
    if gpu_out.num_tokens != cpu_out.tokens.len() {
        return Err(format!(
            "[{}] GPU token count ({}) != CPU reference ({})",
            label,
            gpu_out.num_tokens,
            cpu_out.tokens.len()
        ));
    }
    if gpu_out.iterations != cpu_out.iterations {
        return Err(format!(
            "[{}] GPU iterations ({}) != CPU reference ({})",
            label, gpu_out.iterations, cpu_out.iterations
        ));
    }

    // Verify all expected human-readable mangled names exist in `gpu_out.mangled_names`.
    for &exp_name in expected_names {
        if !gpu_out.mangled_names.values().any(|v| v == exp_name) {
            return Err(format!("[{}] missing mangled name '{}' in {:?}", label, exp_name, gpu_out.mangled_names));
        }
    }

    // Verify balanced braces and zero remaining turbofish `::<` in monomorphized output.
    let gpu_toks = gpu_out.tokens.as_slice();
    let mut depth = 0i32;
    for i in 0..gpu_toks.len() {
        if gpu_toks[i].kind == TOK_LBRACE {
            depth += 1;
        } else if gpu_toks[i].kind == TOK_RBRACE {
            depth -= 1;
        }
        if depth < 0 {
            return Err(format!("[{}] negative brace depth at token {}", label, i));
        }
        if i + 1 < gpu_toks.len() && gpu_toks[i].kind == TOK_COLON_COLON && gpu_toks[i + 1].kind == TOK_LT {
            return Err(format!("[{}] leftover turbofish `::<` at token {}", label, i));
        }
    }
    if depth != 0 {
        return Err(format!("[{}] unbalanced braces in output (final depth {})", label, depth));
    }

    // Check multiset of token `(kind, data)` parity against CPU reference (GPU atomic insertion
    // order within a single iteration can permute sibling expanded items, so compare per-token
    // frequencies + exact mangled_names map!).
    if gpu_out.mangled_names != cpu_out.mangled_names {
        return Err(format!(
            "[{}] GPU mangled_names {:?} != CPU {:?}",
            label, gpu_out.mangled_names, cpu_out.mangled_names
        ));
    }
    let mut gpu_counts: HashMap<(u32, u32, u32), usize> = HashMap::new();
    let gpu_hi = gpu_out.tok_hi32.as_slice();
    for i in 0..gpu_toks.len() {
        *gpu_counts.entry((gpu_toks[i].kind, gpu_toks[i].data, gpu_hi[i])).or_insert(0) += 1;
    }
    let mut cpu_counts: HashMap<(u32, u32, u32), usize> = HashMap::new();
    for i in 0..cpu_out.tokens.len() {
        *cpu_counts.entry((cpu_out.tokens[i].kind, cpu_out.tokens[i].data, cpu_out.tok_hi32[i])).or_insert(0) += 1;
    }
    if gpu_counts != cpu_counts {
        return Err(format!("[{}] GPU output token multiset differs from CPU reference", label));
    }

    Ok(())
}

/// Thorough end-to-end GPU test suite for `GpuMonomorphizer` (runs all compute kernels on Metal).
pub fn run_generics_tests(mono: &GpuMonomorphizer) -> Result<(), String> {
    // 1. Fast path: zero generics
    verify_gpu_case(
        mono,
        "fast_path_no_generics",
        "fn add(a: i64, b: i64) -> i64 { if a < b { b } else { a + b } }",
        0,
        0,
        &[],
    )?;

    // 2. Single-param generic fn + dedup of repeated calls
    verify_gpu_case(
        mono,
        "single_param_fn_dedup",
        r#"
        fn id<T>(x: T) -> T { x }
        fn main() -> i64 {
            let a = id::<i64>(42);
            let b = id::<i64>(99);
            let c = id::<bool>(true);
            if c { a + b } else { 0 }
        }
        "#,
        1,
        2,
        &["id__i64", "id__bool"],
    )?;

    // 3. Multi-param generic fn + order sensitivity
    verify_gpu_case(
        mono,
        "multi_param_fn",
        r#"
        pub fn pair_first<A, B>(a: A, b: B) -> A { a }
        fn main() -> i64 {
            let x = pair_first::<i64, bool>(10, true);
            let y = pair_first::<bool, i64>(false, 20);
            if y { x + 1 } else { x }
        }
        "#,
        1,
        2,
        &["pair_first__i64__bool", "pair_first__bool__i64"],
    )?;

    // 4. Generic structs (type annotations + turbofish struct literals)
    verify_gpu_case(
        mono,
        "generic_structs",
        r#"
        struct Boxed<T> { val: T }
        struct Pair<A, B> { first: A, second: B }
        fn main() -> i64 {
            let b: Boxed<i64> = Boxed::<i64> { val: 7 };
            let p: Pair<i64, bool> = Pair::<i64, bool> { first: b.val, second: true };
            let q = Pair::<i64, i64> { first: 1, second: 2 };
            if p.second { p.first + q.first + q.second } else { 0 }
        }
        "#,
        2,
        3,
        &["Boxed__i64", "Pair__i64__bool", "Pair__i64__i64"],
    )?;

    // 5. Generic enum + pattern match + generic helper fn
    verify_gpu_case(
        mono,
        "generic_enum_match",
        r#"
        enum Maybe<T> { Some(T), None }
        fn unwrap_or<T>(m: Maybe<T>, d: T) -> T {
            match m {
                Maybe::<T>::Some(v) => v,
                Maybe::<T>::None => d,
            }
        }
        fn main() -> i64 {
            let x = Maybe::<i64>::Some(42);
            unwrap_or::<i64>(x, 0)
        }
        "#,
        2,
        2,
        &["Maybe__i64", "unwrap_or__i64"],
    )?;

    // 6. Transitive multi-hop generic chain (3-iteration fixpoint)
    verify_gpu_case(
        mono,
        "transitive_chain",
        r#"
        fn leaf<U>(y: U) -> U { y }
        fn mid<T>(x: T) -> T { leaf::<T>(x) }
        fn top<W>(z: W) -> W { mid::<W>(z) }
        fn main() -> i64 { top::<i64>(123) }
        "#,
        3,
        3,
        &["top__i64", "mid__i64", "leaf__i64"],
    )?;

    // 7. Nested generic types with `>>` (TOK_SHR) splitting
    verify_gpu_case(
        mono,
        "nested_generics_shr",
        r#"
        struct Boxed<T> { val: T }
        struct Pair<A, B> { first: A, second: B }
        fn main() -> i64 {
            let inner: Boxed<i64> = Boxed::<i64> { val: 10 };
            let outer: Boxed<Boxed<i64>> = Boxed::<Boxed<i64>> { val: inner };
            let pair: Pair<Boxed<i64>, Boxed<bool>> = Pair::<Boxed<i64>, Boxed<bool>> {
                first: Boxed::<i64> { val: 1 },
                second: Boxed::<bool> { val: true },
            };
            outer.val.val + pair.first.val
        }
        "#,
        2,
        4,
        &["Boxed__i64", "Boxed__bool", "Boxed__Boxed__i64", "Pair__Boxed__i64__Boxed__bool"],
    )?;

    // 8. Recursive generic function (dedup prevents infinite loop)
    verify_gpu_case(
        mono,
        "recursive_generic_fn",
        r#"
        fn countdown<T>(n: i64, v: T) -> T {
            if n <= 0 { v } else { countdown::<T>(n - 1, v) }
        }
        fn main() -> i64 { countdown::<i64>(5, 42) }
        "#,
        1,
        1,
        &["countdown__i64"],
    )?;

    // 9. Generic `impl<T>`, `where` clause, tuple struct with array, and unused generic template
    verify_gpu_case(
        mono,
        "impl_where_tuple_unused",
        r#"
        struct Boxed<T> { val: T }
        impl<T> Boxed<T> {
            fn get(self) -> T { self.val }
        }
        struct Arr<T>([T; 4]);
        fn unused<Z>(z: Z) -> Z where Z: Copy { z }
        fn main() -> i64 {
            let b: Boxed<i64> = Boxed::<i64> { val: 55 };
            let a: Arr<i64> = Arr::<i64>([1, 2, 3, 4]);
            b.get()
        }
        "#,
        4,
        3, // Boxed__i64 (struct) + Boxed__i64 (impl) + Arr__i64 (struct); `unused` stripped
        &["Boxed__i64", "Arr__i64"],
    )?;

    Ok(())
}

// --- Offline CPU Unit Tests (`cargo test --offline --lib generics`) ---

#[cfg(test)]
mod tests {
    use super::*;

    fn render_ident(tok: &Token, src: &[u8], names: &HashMap<u32, String>) -> String {
        if let Some(n) = names.get(&tok.data) {
            return n.clone();
        }
        slice_str(src, tok.offset, tok.len)
    }

    fn run_cpu(src_str: &str) -> CpuMonoResult {
        let src = src_str.as_bytes();
        let (toks, hi32, depth) = lex_rust_reference(src);
        cpu_reference_monomorphize(src, &toks, &hi32, &depth).expect("CPU reference monomorphization failed")
    }

    #[test]
    fn test_repr_c_struct_layouts() {
        assert_eq!(std::mem::size_of::<Token>(), 16);
        assert_eq!(std::mem::size_of::<GenericDef>(), 64);
        assert_eq!(std::mem::align_of::<GenericDef>(), 4);
        assert_eq!(std::mem::size_of::<InstantiationRecord>(), 64);
        assert_eq!(std::mem::align_of::<InstantiationRecord>(), 4);
        assert_eq!(std::mem::size_of::<MonoDiscoverParams>(), 32);
        assert_eq!(std::mem::size_of::<MonoImplParams>(), 32);
        assert_eq!(std::mem::size_of::<MonoExpandParams>(), 16);
    }

    #[test]
    fn test_mangling_determinism_and_order_sensitivity() {
        let (h1, n1) = mangle_name("id", &["i64"]);
        let (h2, n2) = mangle_name("id", &["i64"]);
        let (h3, n3) = mangle_name("id", &["bool"]);
        assert_eq!(h1, h2);
        assert_eq!(n1, "id__i64");
        assert_eq!(n2, "id__i64");
        assert_ne!(h1, h3);
        assert_eq!(n3, "id__bool");
        assert_ne!(h1, 0);
        assert_ne!(h3, 0);

        // Parameter order sensitivity: Pair<i64, bool> != Pair<bool, i64>
        let (p_ib, s_ib) = mangle_name("Pair", &["i64", "bool"]);
        let (p_bi, s_bi) = mangle_name("Pair", &["bool", "i64"]);
        assert_ne!(p_ib, p_bi);
        assert_eq!(s_ib, "Pair__i64__bool");
        assert_eq!(s_bi, "Pair__bool__i64");

        // Exact parity with chained fnv1a_combine
        let manual = fnv1a_combine(fnv1a_combine(fnv1a_32(b"Pair"), fnv1a_32(b"i64")), fnv1a_32(b"bool"));
        assert_eq!(p_ib, manual);
        assert_eq!(mangle_hash(fnv1a_32(b"Pair"), &[fnv1a_32(b"i64"), fnv1a_32(b"bool")]), manual);

        // Distinct dedup keys for struct vs impl with same mangled_hash
        let k_def = compute_dedup_key(h1, 0, false);
        let k_impl = compute_dedup_key(h1, 0, true);
        assert_ne!(k_def, 0);
        assert_ne!(k_impl, 0);
        assert_ne!(k_def, k_impl);
    }

    #[test]
    fn test_skip_layout_inverse_index_mapping() {
        // Template of length 15: [start=10 .. end=25), skips [12..15), [16..19), [20..22)
        let d = GenericDef {
            start_tok: 10,
            end_tok: 25,
            name_tok: 11,
            name_hash: fnv1a_32(b"Boxed"),
            lt_tok: 12,
            gt_tok: 14,
            owner_lt_tok: 16,
            owner_gt_tok: 18,
            where_start: 20,
            where_end: 22,
            def_kind: GEN_KIND_IMPL,
            param_count: 1,
            param_hashes: [fnv1a_32(b"T"), 0, 0, 0],
        };
        let (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2) = cpu_def_skip_layout(&d);
        assert_eq!((raw_len, skip0, skip1, skip2), (15, 3, 3, 2));
        let spec_len = raw_len - (skip0 + skip1 + skip2);
        assert_eq!(spec_len, 7);

        let mut mapped = Vec::new();
        for out_idx in 0..spec_len {
            let mut rel = out_idx;
            if rel >= s0_beg {
                rel += skip0;
            }
            if rel >= s1_beg {
                rel += skip1;
            }
            if rel >= s2_beg {
                rel += skip2;
            }
            mapped.push(d.start_tok + rel);
        }
        assert_eq!(mapped, vec![10, 11, 15, 19, 22, 23, 24]);

        // Also test when owner_lt_tok is INVALID but where clause is present
        let d_fn = GenericDef {
            start_tok: 0,
            end_tok: 12,
            name_tok: 1,
            name_hash: fnv1a_32(b"id"),
            lt_tok: 2,
            gt_tok: 4,
            owner_lt_tok: MONO_INVALID_U32,
            owner_gt_tok: MONO_INVALID_U32,
            where_start: 8,
            where_end: 10,
            def_kind: GEN_KIND_FN,
            param_count: 1,
            param_hashes: [fnv1a_32(b"T"), 0, 0, 0],
        };
        let (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2) = cpu_def_skip_layout(&d_fn);
        assert_eq!((raw_len, skip0, skip1, skip2), (12, 3, 0, 2));
        let mut mapped_fn = Vec::new();
        for out_idx in 0..(raw_len - skip0 - skip1 - skip2) {
            let mut rel = out_idx;
            if rel >= s0_beg {
                rel += skip0;
            }
            if rel >= s1_beg {
                rel += skip1;
            }
            if rel >= s2_beg {
                rel += skip2;
            }
            mapped_fn.push(d_fn.start_tok + rel);
        }
        assert_eq!(mapped_fn, vec![0, 1, 5, 6, 7, 10, 11]);
    }

    #[test]
    fn test_fast_path_no_generics_and_comparisons_untouched() {
        let src = "fn cmp(a: i64, b: i64) -> bool { a < b && b > 0 }";
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 0);
        assert_eq!(res.num_instantiations, 0);
        assert_eq!(res.iterations, 0);
        assert!(res.mangled_names.is_empty());
        assert!(res.tokens.iter().any(|t| t.kind == TOK_LT));
        assert!(res.tokens.iter().any(|t| t.kind == TOK_GT));
    }

    #[test]
    fn test_single_and_multi_param_generic_fns() {
        let src = r#"
            fn id<T>(x: T) -> T { x }
            pub fn pair_first<A, B>(a: A, b: B) -> A { a }
            fn main() -> i64 {
                let x = id::<i64>(42);
                let y = id::<i64>(10);
                let z = pair_first::<i64, bool>(x + y, true);
                z
            }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 2);
        assert_eq!(res.num_instantiations, 2); // id__i64 deduplicated + pair_first__i64__bool
        assert_eq!(res.iterations, 1);

        let (h_id_i64, _) = mangle_name("id", &["i64"]);
        let (h_pf_ib, _) = mangle_name("pair_first", &["i64", "bool"]);
        assert_eq!(res.mangled_names.get(&h_id_i64).map(String::as_str), Some("id__i64"));
        assert_eq!(res.mangled_names.get(&h_pf_ib).map(String::as_str), Some("pair_first__i64__bool"));

        // Verify `id__i64` appears 3 times (2 calls in main + 1 specialized fn definition).
        let id_occurrences = res.tokens.iter().filter(|t| t.kind == TOK_IDENT && t.data == h_id_i64).count();
        assert_eq!(id_occurrences, 3);
        // Verify no `<T>` or `::<` remain.
        assert!(!res.tokens.windows(2).any(|w| w[0].kind == TOK_COLON_COLON && w[1].kind == TOK_LT));
        assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"T")));
        assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"A")));
        assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"B")));
    }

    #[test]
    fn test_generic_structs_and_enums() {
        let src = r#"
            struct Pair<A, B> { first: A, second: B }
            enum Maybe<T> { Some(T), None }
            fn unwrap_or<T>(m: Maybe<T>, d: T) -> T {
                match m {
                    Maybe::<T>::Some(v) => v,
                    Maybe::<T>::None => d,
                }
            }
            fn main() -> i64 {
                let p: Pair<i64, bool> = Pair::<i64, bool> { first: 1, second: true };
                let m = Maybe::<i64>::Some(p.first);
                unwrap_or::<i64>(m, 0)
            }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 3);
        assert_eq!(res.num_instantiations, 3); // Pair__i64__bool, Maybe__i64, unwrap_or__i64
        // Iter 1: rewrites main & expands Pair__i64__bool, Maybe__i64, unwrap_or__i64 (which still has Maybe<i64> / Maybe::<i64>)
        // Iter 2: rewrites Maybe<i64> and Maybe::<i64> inside unwrap_or__i64 (0 new insts!)
        assert_eq!(res.iterations, 2);

        let (h_pair, _) = mangle_name("Pair", &["i64", "bool"]);
        let (h_maybe, _) = mangle_name("Maybe", &["i64"]);
        let (h_unwrap, _) = mangle_name("unwrap_or", &["i64"]);
        assert_eq!(res.mangled_names.get(&h_pair).map(String::as_str), Some("Pair__i64__bool"));
        assert_eq!(res.mangled_names.get(&h_maybe).map(String::as_str), Some("Maybe__i64"));
        assert_eq!(res.mangled_names.get(&h_unwrap).map(String::as_str), Some("unwrap_or__i64"));

        // Verify zero leftover generic `<` or `>` tokens anywhere in the output.
        assert!(!res.tokens.iter().any(|t| t.kind == TOK_LT || t.kind == TOK_GT));
    }

    #[test]
    fn test_transitive_and_recursive_generics() {
        let src = r#"
            fn leaf<U>(y: U) -> U { y }
            fn mid<T>(x: T) -> T { leaf::<T>(x) }
            fn top<W>(z: W) -> W { mid::<W>(z) }
            fn rec<T>(n: i64, v: T) -> T { if n <= 0 { v } else { rec::<T>(n - 1, v) } }
            fn main() -> i64 { top::<i64>(rec::<i64>(5, 7)) }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 4);
        assert_eq!(res.num_instantiations, 4);
        assert_eq!(res.iterations, 3); // Iter 1: top+rec, Iter 2: mid+rewrite rec, Iter 3: leaf

        let names: Vec<&str> = res.mangled_names.values().map(String::as_str).collect();
        for expected in ["top__i64", "mid__i64", "leaf__i64", "rec__i64"] {
            assert!(names.contains(&expected), "missing {} in {:?}", expected, names);
        }
        assert!(!res.tokens.windows(2).any(|w| w[0].kind == TOK_COLON_COLON && w[1].kind == TOK_LT));
    }

    #[test]
    fn test_nested_generics_and_shr_splitting() {
        let src = r#"
            struct Boxed<T> { val: T }
            struct Pair<A, B> { first: A, second: B }
            fn main() -> i64 {
                let a: Boxed<Boxed<Boxed<i64>>> = Boxed::<Boxed<Boxed<i64>>> {
                    val: Boxed::<Boxed<i64>> { val: Boxed::<i64> { val: 42 } }
                };
                let p: Pair<Boxed<i64>, Boxed<bool>> = Pair::<Boxed<i64>, Boxed<bool>> {
                    first: Boxed::<i64> { val: 1 },
                    second: Boxed::<bool> { val: true },
                };
                a.val.val.val + p.first.val
            }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 2);
        // Boxed__i64, Boxed__bool, Boxed__Boxed__i64, Boxed__Boxed__Boxed__i64, Pair__Boxed__i64__Boxed__bool
        assert_eq!(res.num_instantiations, 5);
        assert_eq!(res.iterations, 3);

        let b_i64 = mangle_hash(fnv1a_32(b"Boxed"), &[fnv1a_32(b"i64")]);
        let b_bool = mangle_hash(fnv1a_32(b"Boxed"), &[fnv1a_32(b"bool")]);
        let b_b_i64 = mangle_hash(fnv1a_32(b"Boxed"), &[b_i64]);
        let b_b_b_i64 = mangle_hash(fnv1a_32(b"Boxed"), &[b_b_i64]);
        let pair_bb = mangle_hash(fnv1a_32(b"Pair"), &[b_i64, b_bool]);

        assert_eq!(res.mangled_names.get(&b_i64).map(String::as_str), Some("Boxed__i64"));
        assert_eq!(res.mangled_names.get(&b_bool).map(String::as_str), Some("Boxed__bool"));
        assert_eq!(res.mangled_names.get(&b_b_i64).map(String::as_str), Some("Boxed__Boxed__i64"));
        assert_eq!(res.mangled_names.get(&b_b_b_i64).map(String::as_str), Some("Boxed__Boxed__Boxed__i64"));
        assert_eq!(res.mangled_names.get(&pair_bb).map(String::as_str), Some("Pair__Boxed__i64__Boxed__bool"));

        // Zero leftover `<`, `>`, or `>>` tokens anywhere in the monomorphized stream!
        assert!(!res.tokens.iter().any(|t| t.kind == TOK_LT || t.kind == TOK_GT || t.kind == TOK_SHR));
    }

    #[test]
    fn test_impl_where_tuple_struct_and_unused_elimination() {
        let src = r#"
            struct Boxed<T> { val: T }
            impl<T> Boxed<T> {
                fn get(self) -> T { self.val }
            }
            struct Arr<T>([T; 4]);
            fn unused<Z>(z: Z) -> Z where Z: Copy { z }
            fn main() -> i64 {
                let b: Boxed<i64> = Boxed::<i64> { val: 9 };
                let a: Arr<i64> = Arr::<i64>([1, 2, 3, 4]);
                b.get()
            }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 4);
        assert_eq!(res.num_instantiations, 3); // struct Boxed__i64, impl Boxed__i64, struct Arr__i64
        // `unused` should be completely absent
        assert!(!res.tokens.iter().any(|t| t.kind == TOK_IDENT && t.data == fnv1a_32(b"unused")));
        // `where` should be completely absent
        assert!(!res.tokens.iter().any(|t| t.kind == TOK_KW_WHERE));
        // `impl Boxed__i64` must appear in the output stream
        let (h_box_i64, _) = mangle_name("Boxed", &["i64"]);
        let has_impl_boxed_i64 =
            res.tokens.windows(2).any(|w| w[0].kind == TOK_KW_IMPL && w[1].kind == TOK_IDENT && w[1].data == h_box_i64);
        assert!(has_impl_boxed_i64, "expected `impl Boxed__i64` in monomorphized stream");

        // Verify `Arr__i64([i64; 4]);` kept its array length and substituted T -> i64.
        let (h_arr_i64, _) = mangle_name("Arr", &["i64"]);
        let arr_pos = res
            .tokens
            .iter()
            .position(|t| t.kind == TOK_KW_STRUCT)
            .and_then(|_| {
                res.tokens
                    .windows(2)
                    .position(|w| w[0].kind == TOK_KW_STRUCT && w[1].kind == TOK_IDENT && w[1].data == h_arr_i64)
            })
            .expect("expected `struct Arr__i64`");
        let snippet: Vec<String> = res.tokens[arr_pos..arr_pos + 8]
            .iter()
            .map(|t| {
                if t.kind == TOK_IDENT {
                    render_ident(t, src.as_bytes(), &res.mangled_names)
                } else {
                    slice_str(src.as_bytes(), t.offset, t.len)
                }
            })
            .collect();
        assert_eq!(snippet, vec!["struct", "Arr__i64", "(", "[", "i64", ";", "4", "]"]);
    }

    #[test]
    fn test_four_type_params_substitution() {
        let src = r#"
            fn quad<A, B, C, D>(a: A, b: B, c: C, d: D) -> D { d }
            fn main() -> i64 { quad::<bool, u32, u64, i64>(true, 1, 2, 77) }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 1);
        assert_eq!(res.num_instantiations, 1);
        let (h_q, name_q) = mangle_name("quad", &["bool", "u32", "u64", "i64"]);
        assert_eq!(name_q, "quad__bool__u32__u64__i64");
        assert_eq!(res.mangled_names.get(&h_q).map(String::as_str), Some("quad__bool__u32__u64__i64"));
        // Verify parameter D was substituted to i64 in the return type of specialized `quad`
        let fn_pos = res
            .tokens
            .windows(2)
            .position(|w| w[0].kind == TOK_KW_FN && w[1].kind == TOK_IDENT && w[1].data == h_q)
            .expect("expected specialized quad fn");
        let ret_arrow_pos =
            res.tokens[fn_pos..].iter().position(|t| t.kind == TOK_ARROW).expect("expected return arrow") + fn_pos;
        let ret_ty = res.tokens[ret_arrow_pos + 1];
        assert_eq!(ret_ty.kind, TOK_IDENT);
        assert_eq!(ret_ty.data, fnv1a_32(b"i64"));
    }

    #[test]
    fn test_mutual_recursion_trailing_comma_dot_field_and_pub() {
        let src = r#"
            pub struct Holder<T> { T: i64, val: T }
            pub fn even<T>(n: i64, v: T) -> T { if n == 0 { v } else { odd::<T,>(n - 1, v) } }
            pub fn odd<T>(n: i64, v: T) -> T { if n == 0 { v } else { even::<T>(n - 1, v) } }
            fn get_field<T>(h: Holder<T>) -> i64 { h.T }
            fn main() -> i64 {
                let h = Holder::<i64,> { T: 5, val: 9 };
                even::<i64,>(4, h.val) + get_field::<i64>(h)
            }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 4);
        assert_eq!(res.num_instantiations, 4);
        assert!(!res.tokens.windows(2).any(|w| w[0].kind == TOK_COLON_COLON && w[1].kind == TOK_LT));

        // Verify `h.T` preserved `.T` (did NOT substitute field name `T` to `i64`).
        let has_dot_t = res
            .tokens
            .windows(2)
            .any(|w| w[0].kind == TOK_DOT && w[1].kind == TOK_IDENT && w[1].data == fnv1a_32(b"T"));
        assert!(has_dot_t, "expected field access `.T` to be preserved");

        // Verify no dangling `pub` followed by anything other than `fn`/`struct`/`enum`.
        for w in res.tokens.windows(2) {
            if w[0].kind == TOK_KW_PUB {
                assert!(
                    w[1].kind == TOK_KW_FN || w[1].kind == TOK_KW_STRUCT || w[1].kind == TOK_KW_ENUM,
                    "dangling `pub` before token kind {}",
                    w[1].kind
                );
            }
        }
    }

    #[test]
    fn test_templates_only_and_infinite_polymorphic_recursion_guard() {
        // File with ONLY generic templates and zero concrete code -> empty concrete output.
        let res = run_cpu("fn orphan<T>(x: T) -> T { x } struct Empty<A> { a: A }");
        assert_eq!(res.num_generic_defs, 2);
        assert_eq!(res.num_instantiations, 0);
        assert_eq!(res.tokens.len(), 0);

        // Infinite polymorphic recursion must return Err instead of looping forever.
        let boom = r#"
            struct Wrap<T> { v: T }
            fn boom<T>(x: T) -> i64 { boom::<Wrap<T>>(Wrap::<T> { v: x }) }
            fn main() -> i64 { boom::<i64>(1) }
        "#;
        let (toks, hi32, depth) = lex_rust_reference(boom.as_bytes());
        let err = cpu_reference_monomorphize(boom.as_bytes(), &toks, &hi32, &depth);
        assert!(err.is_err(), "expected non-convergence error on infinite polymorphic recursion");
    }

    #[test]
    fn test_shader_kernel_exports_and_agx_safety() {
        // Strip single-line `//` comments so assertions inspect real MSL code only.
        let code_only: String =
            SHADER_GENERICS.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");

        // Every exported kernel name must exist verbatim as `kernel void <name>(` in generics.metal.
        for &k in GENERICS_KERNELS {
            let needle = format!("kernel void {}(", k);
            assert!(code_only.contains(&needle), "GENERICS_KERNELS entry '{}' missing from generics.metal", k);
        }
        // AGX safety invariants: no nullptr, no switch, no uchar, no backwards-decrementing loops.
        assert!(!code_only.contains("nullptr"), "AGX violation: nullptr found in generics.metal");
        assert!(!code_only.contains("switch"), "Avoid switch statements in generics.metal");
        assert!(!code_only.contains("uchar"), "No uchar needed in generics.metal");
        assert!(!code_only.contains("for (int "), "All loops must be strictly forward uint loops");
        assert!(
            !code_only.contains("k--") && !code_only.contains("i--") && !code_only.contains("p--"),
            "AGX violation: backwards-decrementing loop variable found in generics.metal"
        );
    }

    #[test]
    fn test_generic_trait_impls_and_bounds() {
        let src = r#"
            trait Metric {
                fn score(&self) -> i64;
                fn doubled(&self) -> i64 { self.score() * 2 }
            }
            struct Pair<T> { a: T, b: T }
            impl<T> Pair<T> {
                fn new(a: T, b: T) -> Self { Self { a: a, b: b } }
            }
            impl<T: Copy> Metric for Pair<T> where T: Copy {
                fn score(&self) -> i64 { (self.a as i64) + (self.b as i64) }
            }
            fn eval<M: Metric>(m: &M) -> i64 { m.doubled() }
            fn main() -> i64 {
                let p: Pair<i64> = Pair::<i64>::new(10, 11);
                eval::<Pair<i64>>(&p)
            }
        "#;
        let res = run_cpu(src);
        assert_eq!(res.num_generic_defs, 4); // Pair, inherent impl, trait impl, eval
        let pair_i64_hash = mangle_name("Pair", &["i64"]).0;
        let metric_hash = fnv1a_32(b"Metric");
        // Verify concrete `impl Metric for Pair__i64` was emitted!
        let has_trait_impl = res.tokens.windows(4).any(|w| {
            w[0].kind == TOK_KW_IMPL
                && w[1].kind == TOK_IDENT
                && w[1].data == metric_hash
                && w[2].kind == TOK_KW_FOR
                && w[3].kind == TOK_IDENT
                && w[3].data == pair_i64_hash
        });
        assert!(has_trait_impl, "expected specialized `impl Metric for Pair__i64` in output tokens");
    }
}
