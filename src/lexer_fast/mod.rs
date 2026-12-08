//! Ultra-fast 64-byte SWAR-vectorized GPU lexer dispatch, CPU reference lexer,
//! chunk-boundary differential verification, and 17.9 MB throughput benchmark (Track 4).

use crate::bytecode::*;
use crate::metal::{GpuBuffer, MetalContext};
use crate::scan;

/// 64-byte chunk size for the SWAR-vectorized GPU lexer (4x higher thread parallelism than 256B).
pub const FAST_LEX_CHUNK_SIZE: usize = 64;

/// Metal compute kernel names for the ultra-fast 64-byte SWAR lexer.
pub const FAST_LEX_KERNELS: &[&str] = &["lex_fast_dfa", "lex_fast_count", "lex_fast_emit"];

/// Legacy 256-byte chunk lexer kernel names (kept for backward compatibility & benchmarking).
pub const LEGACY_LEX_KERNELS: &[&str] = &["lex_chunk_dfa", "lex_chunk_count", "lex_chunk_emit"];

/// Output of `lex_fast` in zero-copy unified GPU memory.
pub struct FastLexOutput {
    pub tokens: GpuBuffer<Token>,
    pub tok_hi32: GpuBuffer<u32>,
    pub num_tokens: usize,
    pub gpu_ms: f64,
}

/// Build a standalone `MetalContext` with the scan, fast lexer, and legacy lexer kernels loaded.
pub fn new_lexer_metal_context() -> Result<MetalContext, String> {
    let mut kernels = Vec::with_capacity(scan::SCAN_KERNELS.len() + FAST_LEX_KERNELS.len() + LEGACY_LEX_KERNELS.len());
    kernels.extend_from_slice(scan::SCAN_KERNELS);
    kernels.extend_from_slice(FAST_LEX_KERNELS);
    kernels.extend_from_slice(LEGACY_LEX_KERNELS);

    MetalContext::new(
        &[
            ("common.metal", crate::SHADER_COMMON),
            ("scan.metal", crate::SHADER_SCAN),
            ("lexer.metal", crate::SHADER_LEXER),
        ],
        &kernels,
    )
}

/// Lex raw UTF-8 Rust source bytes on the Apple Metal GPU using 64-byte SWAR-vectorized chunks.
///
/// Uploads `src` directly into a 16-byte-aligned zero-padded unified memory buffer so aligned
/// `uint` and `uint4` loads in `lex_fast_dfa` / `lex_fast_count` / `lex_fast_emit` never read
/// out-of-bounds memory.
pub fn lex_fast(ctx: &MetalContext, src: &[u8]) -> Result<FastLexOutput, String> {
    let src_len = src.len();
    if src_len == 0 {
        return Ok(FastLexOutput {
            tokens: ctx.alloc_buffer::<Token>(0)?,
            tok_hi32: ctx.alloc_buffer::<u32>(0)?,
            num_tokens: 0,
            gpu_ms: 0.0,
        });
    }
    if src_len > u32::MAX as usize {
        return Err("Source exceeds 4GB GPU lexer limit".to_string());
    }

    // Pad upload buffer to 16-byte alignment with trailing zeros (single memcpy straight to shared memory).
    let padded_len = src_len.next_multiple_of(16);
    let mut src_buf = ctx.alloc_buffer::<u8>(padded_len)?;
    {
        let dst = src_buf.as_mut_slice();
        dst[..src_len].copy_from_slice(src);
        dst[src_len..padded_len].fill(0);
    }

    let src_len_u32 = src_len as u32;
    let num_chunks = src_len.div_ceil(FAST_LEX_CHUNK_SIZE);
    let num_chunks_u32 = num_chunks as u32;

    let chunk_dfas = ctx.alloc_buffer::<u64>(num_chunks)?;
    let scanned_dfas = ctx.alloc_buffer::<u64>(num_chunks)?;
    let chunk_counts = ctx.alloc_buffer::<u32>(num_chunks)?;
    let chunk_offsets = ctx.alloc_buffer::<u32>(num_chunks)?;

    // Batch 1: Pass 1A (lex_fast_dfa) -> 1B (scan_dfa) -> 1C (lex_fast_count) -> 1D (scan_u32)
    let batch1 = ctx.begin_batch()?;

    batch1.bind_pipeline(ctx.pipeline("lex_fast_dfa"));
    batch1.set_buffer(0, &src_buf);
    batch1.set_buffer(1, &chunk_dfas);
    batch1.set_bytes(2, &src_len_u32);
    batch1.set_bytes(3, &num_chunks_u32);
    batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

    let _dfa_scratch = scan::encode_scan_dfa(ctx, &batch1, &chunk_dfas, &scanned_dfas, num_chunks)?;

    batch1.bind_pipeline(ctx.pipeline("lex_fast_count"));
    batch1.set_buffer(0, &src_buf);
    batch1.set_buffer(1, &scanned_dfas);
    batch1.set_buffer(2, &chunk_counts);
    batch1.set_bytes(3, &src_len_u32);
    batch1.set_bytes(4, &num_chunks_u32);
    batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

    let tok_count_scratch = scan::encode_scan_u32(ctx, &batch1, &chunk_counts, &chunk_offsets, num_chunks)?;

    let gpu_ms_1 = batch1.commit_and_wait()?;
    let num_tokens = scan::scan_u32_total(&tok_count_scratch) as usize;

    if num_tokens == 0 {
        return Ok(FastLexOutput {
            tokens: ctx.alloc_buffer::<Token>(0)?,
            tok_hi32: ctx.alloc_buffer::<u32>(0)?,
            num_tokens: 0,
            gpu_ms: gpu_ms_1,
        });
    }

    // Batch 2: Pass 1E (lex_fast_emit) -> dense flat Token + hi32 output (zero atomics)
    let tokens = ctx.alloc_buffer::<Token>(num_tokens)?;
    let tok_hi32 = ctx.alloc_buffer::<u32>(num_tokens)?;

    let batch2 = ctx.begin_batch()?;
    batch2.bind_pipeline(ctx.pipeline("lex_fast_emit"));
    batch2.set_buffer(0, &src_buf);
    batch2.set_buffer(1, &scanned_dfas);
    batch2.set_buffer(2, &chunk_offsets);
    batch2.set_buffer(3, &tokens);
    batch2.set_buffer(4, &tok_hi32);
    batch2.set_bytes(5, &src_len_u32);
    batch2.set_bytes(6, &num_chunks_u32);
    batch2.dispatch_threads(num_chunks, SCAN_TG_SIZE);

    let gpu_ms_2 = batch2.commit_and_wait()?;

    Ok(FastLexOutput { tokens, tok_hi32, num_tokens, gpu_ms: gpu_ms_1 + gpu_ms_2 })
}

/// Run the legacy 256-byte chunk GPU lexer (`lex_chunk_*`) for parity and speedup benchmarking.
pub fn lex_legacy(ctx: &MetalContext, src: &[u8]) -> Result<FastLexOutput, String> {
    let src_len = src.len();
    if src_len == 0 {
        return Ok(FastLexOutput {
            tokens: ctx.alloc_buffer::<Token>(0)?,
            tok_hi32: ctx.alloc_buffer::<u32>(0)?,
            num_tokens: 0,
            gpu_ms: 0.0,
        });
    }
    if src_len > u32::MAX as usize {
        return Err("Source exceeds 4GB GPU lexer limit".to_string());
    }

    let src_buf = ctx.upload_slice(src)?;
    let src_len_u32 = src_len as u32;
    let num_chunks = src_len.div_ceil(LEX_CHUNK_SIZE);
    let num_chunks_u32 = num_chunks as u32;

    let chunk_dfas = ctx.alloc_buffer::<u64>(num_chunks)?;
    let scanned_dfas = ctx.alloc_buffer::<u64>(num_chunks)?;
    let chunk_counts = ctx.alloc_buffer::<u32>(num_chunks)?;
    let chunk_offsets = ctx.alloc_buffer::<u32>(num_chunks)?;

    let batch1 = ctx.begin_batch()?;
    batch1.bind_pipeline(ctx.pipeline("lex_chunk_dfa"));
    batch1.set_buffer(0, &src_buf);
    batch1.set_buffer(1, &chunk_dfas);
    batch1.set_bytes(2, &src_len_u32);
    batch1.set_bytes(3, &num_chunks_u32);
    batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

    let _dfa_scratch = scan::encode_scan_dfa(ctx, &batch1, &chunk_dfas, &scanned_dfas, num_chunks)?;

    batch1.bind_pipeline(ctx.pipeline("lex_chunk_count"));
    batch1.set_buffer(0, &src_buf);
    batch1.set_buffer(1, &scanned_dfas);
    batch1.set_buffer(2, &chunk_counts);
    batch1.set_bytes(3, &src_len_u32);
    batch1.set_bytes(4, &num_chunks_u32);
    batch1.dispatch_threads(num_chunks, SCAN_TG_SIZE);

    let tok_count_scratch = scan::encode_scan_u32(ctx, &batch1, &chunk_counts, &chunk_offsets, num_chunks)?;

    let gpu_ms_1 = batch1.commit_and_wait()?;
    let num_tokens = scan::scan_u32_total(&tok_count_scratch) as usize;

    if num_tokens == 0 {
        return Ok(FastLexOutput {
            tokens: ctx.alloc_buffer::<Token>(0)?,
            tok_hi32: ctx.alloc_buffer::<u32>(0)?,
            num_tokens: 0,
            gpu_ms: gpu_ms_1,
        });
    }

    let tokens = ctx.alloc_buffer::<Token>(num_tokens)?;
    let tok_hi32 = ctx.alloc_buffer::<u32>(num_tokens)?;

    let batch2 = ctx.begin_batch()?;
    batch2.bind_pipeline(ctx.pipeline("lex_chunk_emit"));
    batch2.set_buffer(0, &src_buf);
    batch2.set_buffer(1, &scanned_dfas);
    batch2.set_buffer(2, &chunk_offsets);
    batch2.set_buffer(3, &tokens);
    batch2.set_buffer(4, &tok_hi32);
    batch2.set_bytes(5, &src_len_u32);
    batch2.set_bytes(6, &num_chunks_u32);
    batch2.dispatch_threads(num_chunks, SCAN_TG_SIZE);

    let gpu_ms_2 = batch2.commit_and_wait()?;

    Ok(FastLexOutput { tokens, tok_hi32, num_tokens, gpu_ms: gpu_ms_1 + gpu_ms_2 })
}

mod cpu_num;
mod cpu_ref;
#[cfg(test)]
mod tests;

pub use cpu_num::lex_dec_to_f64_bits_cpu;
pub use cpu_ref::{cpu_reference_lex, run_lexer_verification};
