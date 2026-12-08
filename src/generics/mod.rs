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

use crate::bytecode::{ERR_NONE, SCAN_TG_SIZE, Token, fnv1a_32, fnv1a_combine};
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan::{SCAN_KERNELS, SHADER_SCAN, encode_scan_u32, scan_u32_total};

/// Metal shader source for GPU generics & prefix-sum/gather monomorphization.
pub const SHADER_GENERICS: &str = concat!(
    include_str!("../shaders/generics/defs_and_parse.metal"),
    "\n",
    include_str!("../shaders/generics/rewrite_and_expand.metal"),
);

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

pub(super) const MONO_SALT_DEF: u32 = 0x5A5A_5A5A;
pub(super) const MONO_SALT_IMPL: u32 = 0xA5A5_A5A5;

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

pub(super) fn slice_str(src: &[u8], offset: u32, len: u32) -> String {
    let start = (offset as usize).min(src.len());
    let end = start.saturating_add(len as usize).min(src.len());
    String::from_utf8_lossy(&src[start..end]).into_owned()
}

pub(super) fn build_mangled_names(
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

mod cpu_lex;
mod cpu_ref;
mod gpu_suite;
#[cfg(test)]
mod tests;

pub use cpu_lex::lex_rust_reference;
pub use cpu_ref::{CpuMonoResult, cpu_reference_monomorphize};
pub use gpu_suite::run_generics_tests;
