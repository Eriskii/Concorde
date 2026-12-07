//! Ultra-fast 64-byte SWAR-vectorized GPU lexer dispatch, CPU reference lexer,
//! chunk-boundary differential verification, and 17.9 MB throughput benchmark (Track 4).

use crate::bench::generate_synthetic_rust;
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

// =============================================================================
// PURE-CPU REFERENCE LEXER (EXACT 1:1 SPEC PARITY WITH `lexer.metal`)
// =============================================================================

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn is_alpha(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

#[inline]
fn is_ident_cont(b: u8) -> bool {
    is_alpha(b) || is_digit(b)
}

#[inline]
fn classify_ident_or_kw_cpu(bytes: &[u8]) -> u32 {
    match bytes {
        b"_" => TOK_UNDERSCORE,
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
        _ => TOK_IDENT,
    }
}

const LEX_POW5_POS_HI: [u64; 9] = [
    0xa000_0000_0000_0000,
    0xc800_0000_0000_0000,
    0x9c40_0000_0000_0000,
    0xbebc_2000_0000_0000,
    0x8e1b_c9bf_0400_0000,
    0x9dc5_ada8_2b70_b59d,
    0xc278_1f49_ffcf_a6d5,
    0x93ba_47c9_80e9_8cdf,
    0xaa7e_ebfb_9df9_de8d,
];
const LEX_POW5_POS_LO: [u64; 9] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0x0000_0000_0000_0000,
    0xf020_0000_0000_0000,
    0x3cbf_6b71_c76b_25fb,
    0xc66f_336c_36b1_0137,
    0xddbb_901b_98fe_eab8,
];
const LEX_POW5_POS_E: [i32; 9] = [2, 4, 9, 18, 37, 74, 148, 297, 594];

const LEX_POW5_NEG_HI: [u64; 9] = [
    0xcccc_cccc_cccc_cccc,
    0xa3d7_0a3d_70a3_d70a,
    0xd1b7_1758_e219_652b,
    0xabcc_7711_8461_cefc,
    0xe695_94be_c44d_e15b,
    0xcfb1_1ead_4539_94ba,
    0xa87f_ea27_a539_e9a5,
    0xddd0_467c_64bc_e4a0,
    0xc031_4325_637a_1939,
];
const LEX_POW5_NEG_LO: [u64; 9] = [
    0xcccc_cccc_cccc_cccd,
    0x3d70_a3d7_0a3d_70a4,
    0xd3c3_6113_404e_a4a9,
    0xfdc2_0d2b_36ba_7c3d,
    0x4c2e_be68_7989_a9b4,
    0x67de_18ed_a581_4af2,
    0x3f23_98d7_47b3_6224,
    0xac7c_b3f6_d05d_dbdf,
    0xfa91_1155_fefb_5309,
];
const LEX_POW5_NEG_E: [i32; 9] = [-3, -5, -10, -19, -38, -75, -149, -298, -595];

#[inline]
fn mulhi_u64(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) >> 64) as u64
}

#[inline]
fn lex_mul128_norm_cpu(a_hi: &mut u64, a_lo: &mut u64, a_e: &mut i32, b_hi: u64, b_lo: u64, b_e: i32) {
    let mut hh = mulhi_u64(*a_hi, b_hi);
    let hl = a_hi.wrapping_mul(b_hi);
    let m1 = mulhi_u64(*a_hi, b_lo);
    let m2 = mulhi_u64(*a_lo, b_hi);
    let s1 = hl.wrapping_add(m1);
    let c1 = u64::from(s1 < hl);
    let mut s2 = s1.wrapping_add(m2);
    let c2 = u64::from(s2 < s1);
    hh = hh.wrapping_add(c1).wrapping_add(c2);
    let mut e = *a_e + b_e + 1;
    if (hh >> 63) == 0 {
        hh = (hh << 1) | (s2 >> 63);
        s2 <<= 1;
        e -= 1;
    }
    *a_hi = hh;
    *a_lo = s2;
    *a_e = e;
}

/// Pure-integer 128-bit exact decimal -> IEEE-754 `f64` bits converter (1:1 mirror of `lexer.metal`).
pub fn lex_dec_to_f64_bits_cpu(mut mant: u64, exp10: i32) -> u64 {
    if mant == 0 {
        return 0;
    }
    if exp10 > 309 {
        return 0x7FF0_0000_0000_0000;
    }
    if exp10 < -342 {
        return 0;
    }
    let mut pow5_exp = exp10;
    let bin_exp = exp10;
    for _ in 0..28 {
        if pow5_exp >= 0 || (mant % 5) != 0 {
            break;
        }
        mant /= 5;
        pow5_exp += 1;
    }

    let lz = mant.leading_zeros();
    let m_hi = mant << lz;
    let m_e = 63 - (lz as i32) + bin_exp;

    let mut acc_hi = 1u64 << 63;
    let mut acc_lo = 0u64;
    let mut acc_e = 0i32;
    if pow5_exp > 0 {
        let q = pow5_exp as u32;
        for bit in 0..9usize {
            if ((q >> bit) & 1) != 0 {
                lex_mul128_norm_cpu(
                    &mut acc_hi,
                    &mut acc_lo,
                    &mut acc_e,
                    LEX_POW5_POS_HI[bit],
                    LEX_POW5_POS_LO[bit],
                    LEX_POW5_POS_E[bit],
                );
            }
        }
    } else if pow5_exp < 0 {
        let q = (-pow5_exp) as u32;
        for bit in 0..9usize {
            if ((q >> bit) & 1) != 0 {
                lex_mul128_norm_cpu(
                    &mut acc_hi,
                    &mut acc_lo,
                    &mut acc_e,
                    LEX_POW5_NEG_HI[bit],
                    LEX_POW5_NEG_LO[bit],
                    LEX_POW5_NEG_E[bit],
                );
            }
        }
    }

    let mut res_hi = m_hi;
    let mut res_lo = 0u64;
    let mut res_e = m_e;
    lex_mul128_norm_cpu(&mut res_hi, &mut res_lo, &mut res_e, acc_hi, acc_lo, acc_e);

    let mut ieee_exp = res_e + 1023;
    if ieee_exp >= 2047 {
        return 0x7FF0_0000_0000_0000;
    }
    if ieee_exp <= 0 {
        let shift = 1 - ieee_exp;
        if shift > 53 {
            return 0;
        }
        let total_shift = (11 + shift) as u32;
        let (mut sig, rem, half) = if total_shift == 64 {
            (0u64, res_hi, 1u64 << 63)
        } else {
            (res_hi >> total_shift, res_hi & ((1u64 << total_shift) - 1), 1u64 << (total_shift - 1))
        };
        if rem > half || (rem == half && (res_lo != 0 || (sig & 1) != 0)) {
            sig += 1;
        }
        return sig;
    }

    let mut sig = res_hi >> 11;
    let rem = res_hi & 0x7FF;
    if rem > 0x400 || (rem == 0x400 && (res_lo != 0 || (sig & 1) != 0)) {
        sig += 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            ieee_exp += 1;
            if ieee_exp >= 2047 {
                return 0x7FF0_0000_0000_0000;
            }
        }
    }
    ((ieee_exp as u64) << 52) | (sig & ((1u64 << 52) - 1))
}

#[allow(dead_code)]
#[inline]
fn scan_num_end_cpu(src: &[u8], p: usize) -> usize {
    let n = src.len();
    let c0 = src[p];
    let mut q = p + 1;
    if c0 == b'0' && q < n {
        let c1 = src[q];
        if matches!(c1, b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
            q += 1;
            while q < n && is_ident_cont(src[q]) {
                q += 1;
            }
            return q;
        }
    }
    while q < n && (is_digit(src[q]) || src[q] == b'_') {
        q += 1;
    }
    let after_single_dot = p > 0 && src[p - 1] == b'.' && !(p >= 2 && src[p - 2] == b'.');
    if !after_single_dot && q + 1 < n && src[q] == b'.' && is_digit(src[q + 1]) {
        q += 2;
        while q < n && (is_digit(src[q]) || src[q] == b'_') {
            q += 1;
        }
    }
    if q < n && (src[q] == b'e' || src[q] == b'E') {
        let mut epos = q + 1;
        if epos < n && (src[epos] == b'+' || src[epos] == b'-') {
            epos += 1;
        }
        if epos < n && is_digit(src[epos]) {
            q = epos + 1;
            while q < n && (is_digit(src[q]) || src[q] == b'_') {
                q += 1;
            }
        }
    }
    while q < n && is_ident_cont(src[q]) {
        q += 1;
    }
    q
}

#[inline]
fn lex_classify_int_suffix_cpu(src: &[u8], s: usize, end: usize) -> u32 {
    match &src[s..end] {
        b"u8" => TOK_INT_U8,
        b"u64" | b"usize" => TOK_INT_U64,
        b"u32" => TOK_INT_U32,
        b"i32" => TOK_INT_I32,
        _ => TOK_INT,
    }
}

#[inline]
fn scan_and_parse_num_cpu(src: &[u8], p: usize) -> (usize, u32, u64) {
    let n = src.len();
    let c0 = src[p];
    let mut q = p + 1;
    if c0 == b'0' && q < n {
        let base: u64 = match src[q] {
            b'x' | b'X' => 16,
            b'b' | b'B' => 2,
            b'o' | b'O' => 8,
            _ => 0,
        };
        if base != 0 {
            q += 1;
            let mut val: u64 = 0;
            let mut parsing = true;
            let mut suf_start = usize::MAX;
            while q < n && is_ident_cont(src[q]) {
                let cq = src[q];
                if parsing && cq != b'_' {
                    let d = if is_digit(cq) {
                        (cq - b'0') as u64
                    } else if base == 16 && (b'a'..=b'f').contains(&cq) {
                        (cq - b'a') as u64 + 10
                    } else if base == 16 && (b'A'..=b'F').contains(&cq) {
                        (cq - b'A') as u64 + 10
                    } else {
                        99
                    };
                    if d < base {
                        val = val.wrapping_mul(base).wrapping_add(d);
                    } else {
                        parsing = false;
                        suf_start = q;
                    }
                }
                q += 1;
            }
            let kind = if suf_start != usize::MAX { lex_classify_int_suffix_cpu(src, suf_start, q) } else { TOK_INT };
            return (q, kind, val);
        }
    }

    let mut int_val = (c0 - b'0') as u64;
    let mut mant = (c0 - b'0') as u64;
    let mut sig_digits: u32 = if c0 != b'0' { 1 } else { 0 };
    let mut exp10: i32 = 0;

    while q < n {
        let cq = src[q];
        if is_digit(cq) {
            let d = (cq - b'0') as u64;
            int_val = int_val.wrapping_mul(10).wrapping_add(d);
            if sig_digits > 0 || d != 0 {
                if sig_digits < 19 {
                    mant = mant * 10 + d;
                    sig_digits += 1;
                } else {
                    exp10 += 1;
                }
            }
            q += 1;
        } else if cq == b'_' {
            q += 1;
        } else {
            break;
        }
    }

    let mut is_float = false;
    let after_single_dot = p > 0 && src[p - 1] == b'.' && !(p >= 2 && src[p - 2] == b'.');
    if !after_single_dot && q + 1 < n && src[q] == b'.' && is_digit(src[q + 1]) {
        is_float = true;
        q += 1;
        while q < n {
            let cq = src[q];
            if is_digit(cq) {
                let d = (cq - b'0') as u64;
                if sig_digits == 0 && d == 0 {
                    exp10 -= 1;
                } else if sig_digits < 19 {
                    mant = mant * 10 + d;
                    sig_digits += 1;
                    exp10 -= 1;
                }
                q += 1;
            } else if cq == b'_' {
                q += 1;
            } else {
                break;
            }
        }
    }

    if q < n && (src[q] == b'e' || src[q] == b'E') {
        let mut epos = q + 1;
        let mut neg_exp = false;
        if epos < n && (src[epos] == b'+' || src[epos] == b'-') {
            neg_exp = src[epos] == b'-';
            epos += 1;
        }
        if epos < n && is_digit(src[epos]) {
            is_float = true;
            let mut eacc: i32 = 0;
            q = epos;
            while q < n {
                let cq = src[q];
                if is_digit(cq) {
                    if eacc < 10000 {
                        eacc = eacc * 10 + (cq - b'0') as i32;
                    }
                    q += 1;
                } else if cq == b'_' {
                    q += 1;
                } else {
                    break;
                }
            }
            exp10 += if neg_exp { -eacc } else { eacc };
        }
    }

    let suf_start = q;
    while q < n && is_ident_cont(src[q]) {
        q += 1;
    }
    if !is_float && q > suf_start && src[suf_start] == b'f' && (q - suf_start) == 3 {
        if (src[suf_start + 1] == b'6' && src[suf_start + 2] == b'4')
            || (src[suf_start + 1] == b'3' && src[suf_start + 2] == b'2')
        {
            is_float = true;
        }
    }

    if is_float {
        (q, TOK_FLOAT, lex_dec_to_f64_bits_cpu(mant, exp10))
    } else {
        let kind = if q > suf_start { lex_classify_int_suffix_cpu(src, suf_start, q) } else { TOK_INT };
        (q, kind, int_val)
    }
}

#[inline]
fn lex_hex_nibble_cpu(c: u8) -> i32 {
    match c {
        b'0'..=b'9' => (c - b'0') as i32,
        b'a'..=b'f' => (c - b'a') as i32 + 10,
        b'A'..=b'F' => (c - b'A') as i32 + 10,
        _ => -1,
    }
}

#[inline]
fn decode_escape_cpu(e: u8) -> u32 {
    match e {
        b'n' => 10,
        b'r' => 13,
        b't' => 9,
        b'0' => 0,
        b'\\' => 92,
        b'\'' => 39,
        b'"' => 34,
        other => other as u32,
    }
}

#[inline]
fn match_char_len_cpu(src: &[u8], p: usize) -> usize {
    let n = src.len();
    if p + 2 >= n {
        return 1;
    }
    let c1 = src[p + 1];
    if c1 == b'\\' {
        if p + 3 < n && src[p + 3] == b'\'' {
            return 4;
        }
        if p + 5 < n
            && src[p + 2] == b'x'
            && lex_hex_nibble_cpu(src[p + 3]) >= 0
            && lex_hex_nibble_cpu(src[p + 4]) >= 0
            && src[p + 5] == b'\''
        {
            return 6;
        }
        if p + 6 < n && src[p + 2] == b'u' && src[p + 3] == b'{' {
            let mut q = p + 4;
            let mut digits = 0usize;
            while q < n && digits < 6 && lex_hex_nibble_cpu(src[q]) >= 0 {
                q += 1;
                digits += 1;
            }
            if digits >= 1 && q + 1 < n && src[q] == b'}' && src[q + 1] == b'\'' {
                return (q + 2) - p;
            }
        }
        return 1;
    }
    if c1 < 0x80 {
        if c1 != b'\'' && src[p + 2] == b'\'' {
            return 3;
        }
        return 1;
    }
    if (c1 & 0xE0) == 0xC0 && p + 3 < n && (src[p + 2] & 0xC0) == 0x80 && src[p + 3] == b'\'' {
        return 4;
    }
    if (c1 & 0xF0) == 0xE0
        && p + 4 < n
        && (src[p + 2] & 0xC0) == 0x80
        && (src[p + 3] & 0xC0) == 0x80
        && src[p + 4] == b'\''
    {
        return 5;
    }
    if (c1 & 0xF8) == 0xF0
        && p + 5 < n
        && (src[p + 2] & 0xC0) == 0x80
        && (src[p + 3] & 0xC0) == 0x80
        && (src[p + 4] & 0xC0) == 0x80
        && src[p + 5] == b'\''
    {
        return 6;
    }
    1
}

#[inline]
fn decode_char_lit_cpu(src: &[u8], p: usize, clen: usize) -> u32 {
    let c1 = src[p + 1];
    if c1 == b'\\' {
        if clen == 4 {
            return decode_escape_cpu(src[p + 2]);
        }
        if clen == 6 && src[p + 2] == b'x' {
            return ((lex_hex_nibble_cpu(src[p + 3]) as u32) << 4) | (lex_hex_nibble_cpu(src[p + 4]) as u32);
        }
        let mut cp = 0u32;
        for q in (p + 4)..(p + clen - 2) {
            cp = (cp << 4) | (lex_hex_nibble_cpu(src[q]) as u32);
        }
        return cp;
    }
    if clen == 3 {
        return c1 as u32;
    }
    if clen == 4 {
        return (((c1 as u32) & 0x1F) << 6) | ((src[p + 2] as u32) & 0x3F);
    }
    if clen == 5 {
        return (((c1 as u32) & 0x0F) << 12) | (((src[p + 2] as u32) & 0x3F) << 6) | ((src[p + 3] as u32) & 0x3F);
    }
    (((c1 as u32) & 0x07) << 18)
        | (((src[p + 2] as u32) & 0x3F) << 12)
        | (((src[p + 3] as u32) & 0x3F) << 6)
        | ((src[p + 4] as u32) & 0x3F)
}

/// Pure-CPU reference lexer returning `(kind, offset, len, data, hi32)` for every token.
///
/// Covers all Rust keywords, operators, punctuation, standalone `_`, char literals vs lifetimes,
/// 64-bit integer literals, escaped string literals, line comments, and nested `/* /* */ */`
/// block comments (saturating at depth 3 to match the 16-state GPU DFA identically).
pub fn cpu_reference_lex(src: &[u8]) -> Vec<(u32, u32, u32, u32, u32)> {
    let n = src.len();
    let mut out = Vec::with_capacity(n / 4);
    let mut p = 0usize;

    while p < n {
        let c = src[p];
        if is_ws(c) {
            p += 1;
            continue;
        }

        // Slash: line comment, nested block comment, `/=`, or `/`
        if c == b'/' {
            let c1 = if p + 1 < n { src[p + 1] } else { 0 };
            if c1 == b'/' {
                p += 2;
                while p < n && src[p] != b'\n' {
                    p += 1;
                }
                if p < n {
                    p += 1;
                }
                continue;
            } else if c1 == b'*' {
                p += 2;
                let mut depth = 1u32;
                while p < n && depth > 0 {
                    if src[p] == b'/' && p + 1 < n && src[p + 1] == b'*' {
                        depth = (depth + 1).min(3);
                        p += 2;
                    } else if src[p] == b'*' && p + 1 < n && src[p + 1] == b'/' {
                        depth -= 1;
                        p += 2;
                    } else {
                        p += 1;
                    }
                }
                continue;
            } else if c1 == b'=' {
                out.push((TOK_SLASH_EQ, p as u32, 2, 0, 0));
                p += 2;
                continue;
            } else {
                out.push((TOK_SLASH, p as u32, 1, 0, 0));
                p += 1;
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
            out.push((TOK_STRING, start as u32, (p - start) as u32, 0, 0));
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
            out.push((TOK_STRING, start as u32, (p - start) as u32, 0, 1));
            continue;
        }

        // Byte char literal (`b'x'`, `b'\n'`, `b'\xHH'`)
        if c == b'b' && p + 1 < n && src[p + 1] == b'\'' {
            let clen = match_char_len_cpu(src, p + 1);
            if clen >= 3 {
                let val = decode_char_lit_cpu(src, p + 1, clen);
                out.push((TOK_CHAR, p as u32, (1 + clen) as u32, val, 1));
                p += 1 + clen;
                continue;
            }
        }

        // Char literal (`'x'`, `'\n'`, `'\xHH'`, `'\u{...}'`, UTF-8) vs lifetime apostrophe (`'a`, `'static`)
        if c == b'\'' {
            let clen = match_char_len_cpu(src, p);
            if clen >= 3 {
                let val = decode_char_lit_cpu(src, p, clen);
                out.push((TOK_CHAR, p as u32, clen as u32, val, 0));
            } else {
                out.push((TOK_APOSTROPHE, p as u32, 1, 0, 0));
            }
            p += clen;
            continue;
        }

        // Identifier, keyword, or standalone `_`
        if is_alpha(c) {
            let start = p;
            p += 1;
            while p < n && is_ident_cont(src[p]) {
                p += 1;
            }
            let slice = &src[start..p];
            let kind = classify_ident_or_kw_cpu(slice);
            let data = if kind == TOK_IDENT { fnv1a_32(slice) } else { 0 };
            out.push((kind, start as u32, (p - start) as u32, data, 0));
            continue;
        }

        // Integer or IEEE-754 f64 float literal
        if is_digit(c) {
            let start = p;
            let (next_p, nkind, val) = scan_and_parse_num_cpu(src, start);
            p = next_p;
            out.push((nkind, start as u32, (p - start) as u32, (val & 0xFFFF_FFFF) as u32, (val >> 32) as u32));
            continue;
        }

        // Operators & multi-char punctuation
        let c1 = if p + 1 < n { src[p + 1] } else { 0 };
        let c2 = if p + 2 < n { src[p + 2] } else { 0 };
        let (kind, len) = match c {
            b'+' => {
                if c1 == b'=' {
                    (TOK_PLUS_EQ, 2)
                } else {
                    (TOK_PLUS, 1)
                }
            }
            b'-' => {
                if c1 == b'>' {
                    (TOK_ARROW, 2)
                } else if c1 == b'=' {
                    (TOK_MINUS_EQ, 2)
                } else {
                    (TOK_MINUS, 1)
                }
            }
            b'*' => {
                if c1 == b'=' {
                    (TOK_STAR_EQ, 2)
                } else {
                    (TOK_STAR, 1)
                }
            }
            b'%' => {
                if c1 == b'=' {
                    (TOK_PERCENT_EQ, 2)
                } else {
                    (TOK_PERCENT, 1)
                }
            }
            b'^' => {
                if c1 == b'=' {
                    (TOK_CARET_EQ, 2)
                } else {
                    (TOK_CARET, 1)
                }
            }
            b'!' => {
                if c1 == b'=' {
                    (TOK_BANG_EQ, 2)
                } else {
                    (TOK_BANG, 1)
                }
            }
            b'=' => {
                if c1 == b'=' {
                    (TOK_EQ_EQ, 2)
                } else if c1 == b'>' {
                    (TOK_FAT_ARROW, 2)
                } else {
                    (TOK_EQ, 1)
                }
            }
            b'&' => {
                if c1 == b'&' {
                    (TOK_AMP_AMP, 2)
                } else if c1 == b'=' {
                    (TOK_AMP_EQ, 2)
                } else {
                    (TOK_AMP, 1)
                }
            }
            b'|' => {
                if c1 == b'|' {
                    (TOK_PIPE_PIPE, 2)
                } else if c1 == b'=' {
                    (TOK_PIPE_EQ, 2)
                } else {
                    (TOK_PIPE, 1)
                }
            }
            b'<' => {
                if c1 == b'<' && c2 == b'=' {
                    (TOK_SHL_EQ, 3)
                } else if c1 == b'<' {
                    (TOK_SHL, 2)
                } else if c1 == b'=' {
                    (TOK_LE, 2)
                } else {
                    (TOK_LT, 1)
                }
            }
            b'>' => {
                if c1 == b'>' && c2 == b'=' {
                    (TOK_SHR_EQ, 3)
                } else if c1 == b'>' {
                    (TOK_SHR, 2)
                } else if c1 == b'=' {
                    (TOK_GE, 2)
                } else {
                    (TOK_GT, 1)
                }
            }
            b':' => {
                if c1 == b':' {
                    (TOK_COLON_COLON, 2)
                } else {
                    (TOK_COLON, 1)
                }
            }
            b'.' => {
                if c1 == b'.' && c2 == b'=' {
                    (TOK_DOT_DOT_EQ, 3)
                } else if c1 == b'.' {
                    (TOK_DOT_DOT, 2)
                } else {
                    (TOK_DOT, 1)
                }
            }
            b'(' => (TOK_LPAREN, 1),
            b')' => (TOK_RPAREN, 1),
            b'{' => (TOK_LBRACE, 1),
            b'}' => (TOK_RBRACE, 1),
            b'[' => (TOK_LBRACKET, 1),
            b']' => (TOK_RBRACKET, 1),
            b',' => (TOK_COMMA, 1),
            b';' => (TOK_SEMI, 1),
            b'?' => (TOK_QUESTION, 1),
            b'@' => (TOK_AT, 1),
            b'#' => (TOK_HASH, 1),
            b'~' => (TOK_TILDE, 1),
            _ => (TOK_UNKNOWN, 1),
        };
        out.push((kind, p as u32, len as u32, 0, 0));
        p += len;
    }

    out
}

// =============================================================================
// DIFFERENTIAL GPU VERIFICATION & 17.9 MB THROUGHPUT BENCHMARK
// =============================================================================

fn compare_gpu_vs_cpu(label: &str, gpu: &FastLexOutput, expected: &[(u32, u32, u32, u32, u32)]) -> Result<(), String> {
    if gpu.num_tokens != expected.len() {
        return Err(format!("[{}] token count mismatch: cpu={} gpu={}", label, expected.len(), gpu.num_tokens));
    }
    let toks = gpu.tokens.as_slice();
    let hi = gpu.tok_hi32.as_slice();
    for (i, &(ek, eo, el, ed, eh)) in expected.iter().enumerate() {
        let t = toks[i];
        let h = hi[i];
        if t.kind != ek || t.offset != eo || t.len != el || t.data != ed || h != eh {
            return Err(format!(
                "[{}] mismatch at token {}: expected=(kind={}, off={}, len={}, data={}, hi={}) \
                 got=(kind={}, off={}, len={}, data={}, hi={})",
                label, i, ek, eo, el, ed, eh, t.kind, t.offset, t.len, t.data, h
            ));
        }
    }
    Ok(())
}

/// Differentially verify `lex_fast` against `cpu_reference_lex` across every 64-byte chunk boundary
/// offset `56..=72` (plus tricky edge cases) and benchmark `lex_fast` vs legacy `lex_chunk` on 17.9 MB.
pub fn run_lexer_verification(ctx: &MetalContext) -> Result<(), String> {
    println!("Running Track 4 fast GPU lexer verification on {}...", ctx.device_name());

    let payloads: &[(&str, &str)] = &[
        (
            "full_rust_tokens",
            "pub mod m { use core::mem; trait Foo where Self: Sized { type Out; } \
             const N: i64 = 0x1_0000_0005; struct S<'a> { x: &'a i64 } enum E { A, B(i64) } \
             impl<'a> S<'a> { fn go(&self, ref v: i64) -> i64 { \
             for i in 0..=10 { let _ = i as i64; } \
             match v { 0..5 => 1, _ => 2 } } } /* outer /* mid /* deep */ mid */ outer */ \
             // line /* fake\n let ok = a <<= 2; a >>= 1; a /= 3; let q = x? @ # ~; }",
        ),
        (
            "chars_and_lifetimes",
            "fn lt<'a, 'static>(x: &'a mut i64) -> i64 { \
             let c0 = 'a'; let c1 = '0'; let c2 = ' '; let c3 = '/'; let c4 = '*'; \
             let e0 = '\\n'; let e1 = '\\t'; let e2 = '\\r'; let e3 = '\\0'; \
             let e4 = '\\''; let e5 = '\\\\'; let div = 'a'/'b'; \
             let arr = ['a','b','c','d','e','f','g']; /* ' */'z' // '\\n'y'\n 0 }",
        ),
        ("op_boundary_torture", "a..=b..c.d::e:f=>g==h=i->j<<=k<<l<=m<n>>=o>>p>=q>r/==s/* c */==t\"hi \\\" /* //\"u"),
        (
            "long_spanning_tokens",
            "let very_long_identifier_spanning_well_past_a_single_sixty_four_byte_chunk_boundary_1234567890 = \
             \"a very long string literal that crosses multiple 64-byte chunk boundaries with \\\"escapes\\\" inside!\"; \
             /* a very long block comment /* nested inside multiple 64-byte chunks */ still going past 128 bytes */ ok",
        ),
    ];

    // 1. Differential test across EVERY chunk boundary offset 56..=72 for every payload!
    for &(name, payload) in payloads {
        for pad in 56..=72 {
            let mut src = " ".repeat(pad);
            src.push_str(payload);
            let bytes = src.as_bytes();
            let cpu = cpu_reference_lex(bytes);
            let gpu = lex_fast(ctx, bytes)?;
            let label = format!("{}:pad={}", name, pad);
            compare_gpu_vs_cpu(&label, &gpu, &cpu)?;
        }
    }
    println!("  [PASS] Differential GPU vs CPU parity across all chunk boundary offsets 56..=72");

    // 2. Corner lengths: empty, comments-only, 1..=66 bytes (every alignment mod 4, 16, 64)
    let corner_cases: &[(&str, &[u8])] = &[
        ("empty", b""),
        ("ws_only", b"   \t\r\n   "),
        ("comments_only", b"/* nested /* block */ */ // line"),
        ("1B", b"_"),
        ("2B", b"::"),
        ("3B", b"..="),
        ("4B", b"'\\n'"),
        ("15B", b"fn a()->i64{0}"),
        ("16B", b"fn ab()->i64{0;}"),
        ("63B", b"fn f(x: i64) -> i64 { match x { 0..=9 => x + 1, _ => x - 1 } } "),
        ("64B", b"fn f(x: i64) -> i64 { match x { 0..=9 => x + 1, _ => x - 1 } }  "),
        ("65B", b"fn f(x: i64) -> i64 { match x { 0..=9 => x + 1, _ => x - 1 } }  x"),
    ];
    for &(name, bytes) in corner_cases {
        let cpu = cpu_reference_lex(bytes);
        let gpu = lex_fast(ctx, bytes)?;
        compare_gpu_vs_cpu(name, &gpu, &cpu)?;
    }
    println!("  [PASS] Corner lengths (0B..65B, empty, comments-only, unaligned tails)");

    // 3. 17.9 MB (~950K LOC) benchmark: `lex_fast` (64B SWAR) vs legacy `lex_chunk` (256B scalar)
    let (big_src, actual_loc) = generate_synthetic_rust(1_000_000);
    let big_bytes = big_src.as_bytes();
    let mb = big_bytes.len() as f64 / (1024.0 * 1024.0);
    let gb = big_bytes.len() as f64 / 1e9;

    // Exact parity check between lex_fast and lex_legacy on the full 17.9 MB corpus
    let fast_out = lex_fast(ctx, big_bytes)?;
    let legacy_out = lex_legacy(ctx, big_bytes)?;
    if fast_out.num_tokens != legacy_out.num_tokens {
        return Err(format!(
            "17.9 MB token count mismatch: fast={} legacy={}",
            fast_out.num_tokens, legacy_out.num_tokens
        ));
    }
    let ft = fast_out.tokens.as_slice();
    let fh = fast_out.tok_hi32.as_slice();
    let lt = legacy_out.tokens.as_slice();
    let lh = legacy_out.tok_hi32.as_slice();
    for i in 0..fast_out.num_tokens {
        if ft[i] != lt[i] || fh[i] != lh[i] {
            return Err(format!(
                "17.9 MB token mismatch at {}: fast=({:?}, {}) legacy=({:?}, {})",
                i, ft[i], fh[i], lt[i], lh[i]
            ));
        }
    }
    println!(
        "  [PASS] 17.9 MB ({} LOC, {} tokens) bit-for-bit parity between lex_fast and lex_chunk",
        actual_loc, fast_out.num_tokens
    );

    let iters = 5usize;
    let mut best_fast_ms = fast_out.gpu_ms;
    let mut best_legacy_ms = legacy_out.gpu_ms;
    for _ in 1..iters {
        let f = lex_fast(ctx, big_bytes)?;
        best_fast_ms = best_fast_ms.min(f.gpu_ms);
        let l = lex_legacy(ctx, big_bytes)?;
        best_legacy_ms = best_legacy_ms.min(l.gpu_ms);
    }

    let fast_loc_s = (actual_loc as f64) / (best_fast_ms / 1000.0) / 1e6;
    let legacy_loc_s = (actual_loc as f64) / (best_legacy_ms / 1000.0) / 1e6;
    let fast_gb_s = gb / (best_fast_ms / 1000.0);
    let legacy_gb_s = gb / (best_legacy_ms / 1000.0);
    let speedup = if best_fast_ms > 0.0 { best_legacy_ms / best_fast_ms } else { 0.0 };

    println!(
        "\nBenchmark ({:.2} MB, {} LOC, {} tokens, best of {} runs):\n  \
         legacy lex_chunk (256B): {:6.2} ms  ({:7.2}M LOC/s, {:5.2} GB/s)\n  \
         fast   lex_fast  ( 64B): {:6.2} ms  ({:7.2}M LOC/s, {:5.2} GB/s)  -> {:.2}x speedup",
        mb,
        actual_loc,
        fast_out.num_tokens,
        iters,
        best_legacy_ms,
        legacy_loc_s,
        legacy_gb_s,
        best_fast_ms,
        fast_loc_s,
        fast_gb_s,
        speedup
    );

    Ok(())
}

// =============================================================================
// CPU UNIT TESTS & PARALLEL CHUNKED ALGORITHM VERIFICATION
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<u32> {
        cpu_reference_lex(src.as_bytes()).into_iter().map(|t| t.0).collect()
    }

    #[test]
    fn test_all_rust_keywords_and_underscore() {
        let src = "fn let mut if else while loop break continue return true false pub \
                   struct enum match impl trait const for in as self Self type mod use where ref \
                   _ _foo __ a_b";
        let toks = cpu_reference_lex(src.as_bytes());
        let expected_kinds = vec![
            TOK_KW_FN,
            TOK_KW_LET,
            TOK_KW_MUT,
            TOK_KW_IF,
            TOK_KW_ELSE,
            TOK_KW_WHILE,
            TOK_KW_LOOP,
            TOK_KW_BREAK,
            TOK_KW_CONTINUE,
            TOK_KW_RETURN,
            TOK_KW_TRUE,
            TOK_KW_FALSE,
            TOK_KW_PUB,
            TOK_KW_STRUCT,
            TOK_KW_ENUM,
            TOK_KW_MATCH,
            TOK_KW_IMPL,
            TOK_KW_TRAIT,
            TOK_KW_CONST,
            TOK_KW_FOR,
            TOK_KW_IN,
            TOK_KW_AS,
            TOK_KW_SELF_VAL,
            TOK_KW_SELF_TY,
            TOK_KW_TYPE,
            TOK_KW_MOD,
            TOK_KW_USE,
            TOK_KW_WHERE,
            TOK_KW_REF,
            TOK_UNDERSCORE,
            TOK_IDENT,
            TOK_IDENT,
            TOK_IDENT,
        ];
        let got_kinds: Vec<u32> = toks.iter().map(|t| t.0).collect();
        assert_eq!(got_kinds, expected_kinds);

        // Standalone `_` has data == 0; `_foo`, `__`, `a_b` are TOK_IDENT with FNV-1a hashes.
        assert_eq!(toks[29].3, 0);
        assert_eq!(toks[30].3, fnv1a_32(b"_foo"));
        assert_eq!(toks[31].3, fnv1a_32(b"__"));
        assert_eq!(toks[32].3, fnv1a_32(b"a_b"));
    }

    #[test]
    fn test_all_new_operators_and_punctuation() {
        let src = ". .. ..= : :: = == => -> ? @ # ~ <<= << <= < >>= >> >= > += -= *= /= %= &= |= ^= && || != !";
        assert_eq!(
            kinds(src),
            vec![
                TOK_DOT,
                TOK_DOT_DOT,
                TOK_DOT_DOT_EQ,
                TOK_COLON,
                TOK_COLON_COLON,
                TOK_EQ,
                TOK_EQ_EQ,
                TOK_FAT_ARROW,
                TOK_ARROW,
                TOK_QUESTION,
                TOK_AT,
                TOK_HASH,
                TOK_TILDE,
                TOK_SHL_EQ,
                TOK_SHL,
                TOK_LE,
                TOK_LT,
                TOK_SHR_EQ,
                TOK_SHR,
                TOK_GE,
                TOK_GT,
                TOK_PLUS_EQ,
                TOK_MINUS_EQ,
                TOK_STAR_EQ,
                TOK_SLASH_EQ,
                TOK_PERCENT_EQ,
                TOK_AMP_EQ,
                TOK_PIPE_EQ,
                TOK_CARET_EQ,
                TOK_AMP_AMP,
                TOK_PIPE_PIPE,
                TOK_BANG_EQ,
                TOK_BANG,
            ]
        );
    }

    #[test]
    fn test_char_literals_and_lifetimes() {
        let src = r#"'a' '0' ' ' '/' '\n' '\t' '\r' '\0' '\'' '\\' 'a 'static &'life mut T"#;
        let toks = cpu_reference_lex(src.as_bytes());

        // First 10 tokens are TOK_CHAR with exact decoded scalar values
        let expected_chars: &[(u32, u32)] = &[
            (3, b'a' as u32),
            (3, b'0' as u32),
            (3, b' ' as u32),
            (3, b'/' as u32),
            (4, 10),
            (4, 9),
            (4, 13),
            (4, 0),
            (4, 39),
            (4, 92),
        ];
        for (i, &(elen, edata)) in expected_chars.iter().enumerate() {
            assert_eq!(toks[i].0, TOK_CHAR, "char idx {}", i);
            assert_eq!(toks[i].2, elen, "char len idx {}", i);
            assert_eq!(toks[i].3, edata, "char data idx {}", i);
            assert_eq!(toks[i].4, 0);
        }

        // Remaining tokens: `'a` `'static` `&'life mut T`
        let tail_kinds: Vec<u32> = toks[10..].iter().map(|t| t.0).collect();
        assert_eq!(
            tail_kinds,
            vec![
                TOK_APOSTROPHE,
                TOK_IDENT,
                TOK_APOSTROPHE,
                TOK_IDENT,
                TOK_AMP,
                TOK_APOSTROPHE,
                TOK_IDENT,
                TOK_KW_MUT,
                TOK_IDENT,
            ]
        );
    }

    #[test]
    fn test_nested_comments_strings_and_64bit_ints() {
        let src = r#"
            /* level 1 /* level 2 /* level 3 */ back to 2 */ back to 1 */
            // line comment with /* fake and "fake"
            let s = "hello \" /* // \n world";
            let big = 0x1_0000_0005;
            let bin = 0b1010_0101;
            let oct = 0o77;
            let dec = 42i64;
        "#;
        let toks = cpu_reference_lex(src.as_bytes());
        let expected_kinds = vec![
            TOK_KW_LET, TOK_IDENT, TOK_EQ, TOK_STRING, TOK_SEMI, TOK_KW_LET, TOK_IDENT, TOK_EQ, TOK_INT, TOK_SEMI,
            TOK_KW_LET, TOK_IDENT, TOK_EQ, TOK_INT, TOK_SEMI, TOK_KW_LET, TOK_IDENT, TOK_EQ, TOK_INT, TOK_SEMI,
            TOK_KW_LET, TOK_IDENT, TOK_EQ, TOK_INT, TOK_SEMI,
        ];
        let got_kinds: Vec<u32> = toks.iter().map(|t| t.0).collect();
        assert_eq!(got_kinds, expected_kinds);

        // Verify 64-bit integer splitting into (lo32, hi32)
        assert_eq!((toks[8].3, toks[8].4), (5, 1));
        assert_eq!((toks[13].3, toks[13].4), (0xA5, 0));
        assert_eq!((toks[18].3, toks[18].4), (63, 0));
        assert_eq!((toks[23].3, toks[23].4), (42, 0));
    }

    #[test]
    fn test_struct_enum_match_impl_snippet() {
        let src = r#"
            struct Point { x: i64, y: i64 }
            enum Dir { Up, Down(i64) }
            impl Point {
                fn step(&self, d: Dir) -> i64 {
                    match d {
                        Dir::Up => self.y + 1,
                        Dir::Down(k) => self.y - k,
                    }
                }
            }
        "#;
        let k = kinds(src);
        assert!(k.contains(&TOK_KW_STRUCT));
        assert!(k.contains(&TOK_KW_ENUM));
        assert!(k.contains(&TOK_KW_IMPL));
        assert!(k.contains(&TOK_KW_MATCH));
        assert!(k.contains(&TOK_KW_SELF_VAL));
        assert!(k.contains(&TOK_COLON_COLON));
        assert!(k.contains(&TOK_FAT_ARROW));
        assert!(k.contains(&TOK_DOT));
        assert!(k.contains(&TOK_ARROW));
    }

    // -------------------------------------------------------------------------
    // Exact CPU mirror of the GPU 16-state SWAR DFA + chunk boundary sync
    // algorithm in `src/shaders/lexer.metal` to torture-test every single
    // chunk boundary (64B and 256B) offline without needing a GPU context!
    // -------------------------------------------------------------------------

    const DFA_IDENTITY: u64 = 0xFEDCBA9876543210;
    const DFA_STEP_OTHER: u64 = 0x00BBB88855533200;
    const DFA_STEP_SLASH: u64 = 0x008CC59906633221;
    const DFA_STEP_STAR: u64 = 0x00DBDABA78733250;
    const DFA_STEP_QUOTE: u64 = 0x00BBB88855530233;
    const DFA_STEP_BSLASH: u64 = 0x00BBB88855534200;
    const DFA_STEP_NEWLINE: u64 = 0x00BBB88855533000;

    const ST_NORM: u32 = 0;
    const ST_NORM_SLASH: u32 = 1;
    const ST_LINE_CMT: u32 = 2;
    const ST_STR: u32 = 3;
    const ST_B1: u32 = 5;
    const ST_B2: u32 = 8;
    const ST_B3: u32 = 11;

    fn compose_dfa16(first: u64, second: u64) -> u64 {
        let mut out = 0u64;
        for s in 0..16u32 {
            let mid = ((first >> (s * 4)) & 0xF) as u32;
            let fin = (second >> (mid * 4)) & 0xF;
            out |= fin << (s * 4);
        }
        out
    }

    fn compose_dfa16_fast(first: u64, second: u64) -> u64 {
        let f_lo = first as u32;
        let f_hi = (first >> 32) as u32;
        let mut o_lo = 0u32;
        for s in 0..8u32 {
            let mid = (f_lo >> (s * 4)) & 0xF;
            let fin = ((second >> (mid * 4)) & 0xF) as u32;
            o_lo |= fin << (s * 4);
        }
        let mut o_hi = 0u32;
        for s in 0..8u32 {
            let mid = (f_hi >> (s * 4)) & 0xF;
            let fin = ((second >> (mid * 4)) & 0xF) as u32;
            o_hi |= fin << (s * 4);
        }
        (o_lo as u64) | ((o_hi as u64) << 32)
    }

    fn swar_has_zero_byte(x: u32) -> u32 {
        x.wrapping_sub(0x0101_0101) & !x & 0x8080_8080
    }

    fn swar_special_mask(w: u32) -> u32 {
        let x0 = w ^ 0x2F2F_2F2F;
        let x1 = w ^ 0x2A2A_2A2A;
        let x2 = w ^ 0x2222_2222;
        let x3 = w ^ 0x5C5C_5C5C;
        let x4 = w ^ 0x0A0A_0A0A;
        let m = (x0.wrapping_sub(0x0101_0101) & !x0)
            | (x1.wrapping_sub(0x0101_0101) & !x1)
            | (x2.wrapping_sub(0x0101_0101) & !x2)
            | (x3.wrapping_sub(0x0101_0101) & !x3)
            | (x4.wrapping_sub(0x0101_0101) & !x4);
        m & 0x8080_8080
    }

    fn dfa_apply_byte(map: &mut u64, prev_other: &mut bool, c: u8) {
        let (step, is_spec) = match c {
            b'/' => (DFA_STEP_SLASH, true),
            b'*' => (DFA_STEP_STAR, true),
            b'"' => (DFA_STEP_QUOTE, true),
            b'\\' => (DFA_STEP_BSLASH, true),
            b'\n' => (DFA_STEP_NEWLINE, true),
            _ => (DFA_STEP_OTHER, false),
        };
        if is_spec || !*prev_other {
            *map = compose_dfa16_fast(*map, step);
            *prev_other = !is_spec;
        }
    }

    fn dfa_step_fast(st: u32, c: u8) -> u32 {
        let m = match c {
            b'/' => DFA_STEP_SLASH,
            b'*' => DFA_STEP_STAR,
            b'"' => DFA_STEP_QUOTE,
            b'\\' => DFA_STEP_BSLASH,
            b'\n' => DFA_STEP_NEWLINE,
            _ => DFA_STEP_OTHER,
        };
        ((m >> (st * 4)) & 0xF) as u32
    }

    fn is_op_char_sim(c: u8) -> bool {
        matches!(c, b'+' | b'-' | b'*' | b'%' | b'&' | b'|' | b'^' | b'!' | b'=' | b'<' | b'>' | b':' | b'.')
    }

    fn match_op_len_sim(src: &[u8], p: usize) -> usize {
        let c0 = src[p];
        let c1 = if p + 1 < src.len() { src[p + 1] } else { 0 };
        let c2 = if p + 2 < src.len() { src[p + 2] } else { 0 };
        match c0 {
            b'+' | b'*' | b'%' | b'^' | b'!' => {
                if c1 == b'=' {
                    2
                } else {
                    1
                }
            }
            b'-' => {
                if c1 == b'>' || c1 == b'=' {
                    2
                } else {
                    1
                }
            }
            b'=' => {
                if c1 == b'=' || c1 == b'>' {
                    2
                } else {
                    1
                }
            }
            b'&' => {
                if c1 == b'&' || c1 == b'=' {
                    2
                } else {
                    1
                }
            }
            b'|' => {
                if c1 == b'|' || c1 == b'=' {
                    2
                } else {
                    1
                }
            }
            b'<' => {
                if c1 == b'<' && c2 == b'=' {
                    3
                } else if c1 == b'<' || c1 == b'=' {
                    2
                } else {
                    1
                }
            }
            b'>' => {
                if c1 == b'>' && c2 == b'=' {
                    3
                } else if c1 == b'>' || c1 == b'=' {
                    2
                } else {
                    1
                }
            }
            b':' => {
                if c1 == b':' {
                    2
                } else {
                    1
                }
            }
            b'.' => {
                if c1 == b'.' && c2 == b'=' {
                    3
                } else if c1 == b'.' {
                    2
                } else {
                    1
                }
            }
            _ => 1,
        }
    }

    fn match_char_len_sim(src: &[u8], p: usize) -> usize {
        match_char_len_cpu(src, p)
    }

    fn sim_lex_sync_start(src: &[u8], cid: usize, start: usize, end: usize, mut st: u32) -> (usize, u32) {
        let mut p = start;
        if cid > 0 && p < end {
            if st == ST_NORM || st == ST_NORM_SLASH {
                let mut tick_before = false;
                let back_base = start - 11;
                for d in 0..11usize {
                    if src[back_base + d] == b'\'' {
                        tick_before = true;
                    }
                }
                let mut tick_after = false;
                for d in 0..11usize {
                    if start + d < src.len() && src[start + d] == b'\'' {
                        tick_after = true;
                    }
                }
                if tick_before && tick_after {
                    let win = start - 64;
                    let mut safe = win;
                    let mut prev_c = src[win];
                    if prev_c == b'\n' {
                        safe = win + 1;
                    }
                    for i in 1..64usize {
                        let ci = src[win + i];
                        let next_c = if win + i + 1 < src.len() { src[win + i + 1] } else { 0 };
                        if ci == b'\n'
                            || ((ci == b'"' || ci == b';' || ci == b',' || ci == b' ')
                                && prev_c != b'\''
                                && prev_c != b'\\'
                                && next_c != b'\'')
                        {
                            safe = win + i + 1;
                        }
                        prev_c = ci;
                    }
                    let mut k = safe;
                    for _ in 0..64 {
                        if k >= start {
                            break;
                        }
                        if src[k] == b'\'' {
                            k += match_char_len_sim(src, k);
                        } else {
                            k += 1;
                        }
                    }
                    if k > p {
                        return (k, ST_NORM);
                    }
                }
            }

            if st == ST_NORM_SLASH {
                match src[p] {
                    b'/' => {
                        p += 1;
                        st = ST_LINE_CMT;
                    }
                    b'*' => {
                        p += 1;
                        st = ST_B1;
                    }
                    b'=' => {
                        p += 1;
                        st = ST_NORM;
                    }
                    _ => {
                        st = ST_NORM;
                    }
                }
            } else if st == ST_NORM {
                let prev = src[start - 1];
                let cur = src[p];
                let is_nf = |b: u8| is_ident_cont(b) || b == b'.' || b == b'+' || b == b'-';
                if is_nf(prev) && is_nf(cur) {
                    let win = start - 48;
                    let mut run_start = start;
                    for i in 0..48usize {
                        if is_nf(src[win + i]) {
                            if run_start == start {
                                run_start = win + i;
                            }
                        } else {
                            run_start = start;
                        }
                    }
                    if run_start == win && is_ident_cont(prev) && is_ident_cont(cur) {
                        while p < end && is_ident_cont(src[p]) {
                            p += 1;
                        }
                    } else {
                        let mut k = run_start;
                        for _ in 0..48 {
                            if k >= start {
                                break;
                            }
                            let ck = src[k];
                            if is_digit(ck) {
                                k = scan_num_end_cpu(src, k);
                            } else if is_ident_cont(ck) {
                                k += 1;
                                while k < src.len() && is_ident_cont(src[k]) {
                                    k += 1;
                                }
                            } else {
                                k += match_op_len_sim(src, k);
                            }
                        }
                        if k > p {
                            p = k;
                        }
                    }
                } else if prev == b'b' && cur == b'\'' && !is_ident_cont(src[start - 2]) {
                    let clen = match_char_len_sim(src, p);
                    if clen >= 3 {
                        p += clen;
                    }
                } else if prev == b'b' && cur == b'"' && !is_ident_cont(src[start - 2]) {
                    p += 1;
                    while p < src.len() {
                        if src[p] == b'\\' && p + 1 < src.len() {
                            p += 2;
                        } else if src[p] == b'"' {
                            p += 1;
                            break;
                        } else {
                            p += 1;
                        }
                    }
                } else if is_op_char_sim(prev) && is_op_char_sim(cur) {
                    let win = start - 32;
                    let mut run_start = start;
                    for i in 0..32usize {
                        if is_op_char_sim(src[win + i]) {
                            if run_start == start {
                                run_start = win + i;
                            }
                        } else {
                            run_start = start;
                        }
                    }
                    if run_start < start
                        && src[run_start] == b'='
                        && src[run_start - 1] == b'/'
                        && src[run_start - 2] != b'*'
                    {
                        run_start += 1;
                    }
                    let mut k = run_start;
                    for _ in 0..32 {
                        if k >= start {
                            break;
                        }
                        k += match_op_len_sim(src, k);
                    }
                    if k > p {
                        p = k;
                    }
                }
            }
        }
        (p, st)
    }

    /// Simulates the full 5-pass GPU parallel lexer (`lex_fast_dfa` -> `scan_dfa` -> `lex_fast_count` -> `lex_fast_emit`)
    /// with arbitrary chunk size (64 or 256) on CPU to prove mathematical equivalence to `cpu_reference_lex`.
    fn sim_parallel_gpu_lex(src: &[u8], chunk_size: usize) -> Vec<(u32, u32, u32, u32, u32)> {
        if src.is_empty() {
            return Vec::new();
        }
        let n = src.len();
        let padded_len = n.next_multiple_of(16);
        let mut padded = vec![0u8; padded_len];
        padded[..n].copy_from_slice(src);
        let words: Vec<u32> = padded.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        let num_chunks = n.div_ceil(chunk_size);
        let mut chunk_dfas = vec![0u64; num_chunks];

        // Pass 1A: SWAR uint4 DFA per chunk
        for cid in 0..num_chunks {
            let start = cid * chunk_size;
            let end = (start + chunk_size).min(n);
            let mut map = DFA_IDENTITY;
            let mut prev_other = false;

            if chunk_size == 64 && start + 64 <= n {
                let bw = cid * 16;
                for vi in 0..4usize {
                    let v =
                        [words[bw + vi * 4], words[bw + vi * 4 + 1], words[bw + vi * 4 + 2], words[bw + vi * 4 + 3]];
                    let m = [
                        swar_special_mask(v[0]),
                        swar_special_mask(v[1]),
                        swar_special_mask(v[2]),
                        swar_special_mask(v[3]),
                    ];
                    if (m[0] | m[1] | m[2] | m[3]) == 0 {
                        if !prev_other {
                            map = compose_dfa16_fast(map, DFA_STEP_OTHER);
                            prev_other = true;
                        }
                    } else {
                        for k in 0..4 {
                            if m[k] == 0 {
                                if !prev_other {
                                    map = compose_dfa16_fast(map, DFA_STEP_OTHER);
                                    prev_other = true;
                                }
                            } else {
                                for b in v[k].to_le_bytes() {
                                    dfa_apply_byte(&mut map, &mut prev_other, b);
                                }
                            }
                        }
                    }
                }
            } else {
                for &b in &src[start..end] {
                    dfa_apply_byte(&mut map, &mut prev_other, b);
                }
            }
            chunk_dfas[cid] = map;
        }

        // Pass 1B: Exclusive DFA prefix scan
        let mut scanned = vec![DFA_IDENTITY; num_chunks];
        let mut acc = DFA_IDENTITY;
        for cid in 0..num_chunks {
            scanned[cid] = acc;
            acc = compose_dfa16(acc, chunk_dfas[cid]);
        }

        // Pass 1C & 1E: Per-chunk parallel count & emit (must agree 1:1!)
        let mut out = Vec::new();
        for cid in 0..num_chunks {
            let start = cid * chunk_size;
            let end = (start + chunk_size).min(n);
            let entry_st = (scanned[cid] & 0xF) as u32;
            let (mut p, mut st) = sim_lex_sync_start(src, cid, start, end, entry_st);

            let mut chunk_toks = Vec::new();
            for _guard in 0..=chunk_size {
                if p >= end {
                    break;
                }
                if st != ST_NORM {
                    if st == ST_LINE_CMT {
                        while p < end && (p & 3) != 0 && src[p] != b'\n' {
                            p += 1;
                        }
                        if (p & 3) == 0 {
                            while p + 4 <= end && swar_has_zero_byte(words[p >> 2] ^ 0x0A0A_0A0A) == 0 {
                                p += 4;
                            }
                            while p < end && src[p] != b'\n' {
                                p += 1;
                            }
                        }
                        if p < end {
                            st = ST_NORM;
                            p += 1;
                        }
                    } else if st == ST_STR {
                        while p < end && (p & 3) != 0 && src[p] != b'"' && src[p] != b'\\' {
                            p += 1;
                        }
                        if (p & 3) == 0 {
                            while p + 4 <= end {
                                let w = words[p >> 2];
                                if (swar_has_zero_byte(w ^ 0x2222_2222) | swar_has_zero_byte(w ^ 0x5C5C_5C5C)) != 0 {
                                    break;
                                }
                                p += 4;
                            }
                            while p < end && src[p] != b'"' && src[p] != b'\\' {
                                p += 1;
                            }
                        }
                        if p < end {
                            st = dfa_step_fast(st, src[p]);
                            p += 1;
                        }
                    } else if st == ST_B1 || st == ST_B2 || st == ST_B3 {
                        while p < end && (p & 3) != 0 && src[p] != b'/' && src[p] != b'*' {
                            p += 1;
                        }
                        if (p & 3) == 0 {
                            while p + 4 <= end {
                                let w = words[p >> 2];
                                if (swar_has_zero_byte(w ^ 0x2F2F_2F2F) | swar_has_zero_byte(w ^ 0x2A2A_2A2A)) != 0 {
                                    break;
                                }
                                p += 4;
                            }
                            while p < end && src[p] != b'/' && src[p] != b'*' {
                                p += 1;
                            }
                        }
                        if p < end {
                            st = dfa_step_fast(st, src[p]);
                            p += 1;
                        }
                    } else {
                        st = dfa_step_fast(st, src[p]);
                        p += 1;
                    }
                    continue;
                }

                let c = src[p];
                if is_ws(c) {
                    p += 1;
                    if p < end && is_ws(src[p]) {
                        while p < end && (p & 3) != 0 && is_ws(src[p]) {
                            p += 1;
                        }
                        if (p & 3) == 0 {
                            while p + 4 <= end && words[p >> 2] == 0x2020_2020 {
                                p += 4;
                            }
                            while p < end && is_ws(src[p]) {
                                p += 1;
                            }
                        }
                    }
                } else if is_alpha(c) {
                    if c == b'b' && p + 1 < n && src[p + 1] == b'\'' {
                        let clen = match_char_len_sim(src, p + 1);
                        if clen >= 3 {
                            let td = decode_char_lit_cpu(src, p + 1, clen);
                            chunk_toks.push((TOK_CHAR, p as u32, (1 + clen) as u32, td, 1));
                            p += 1 + clen;
                            continue;
                        }
                    } else if c == b'b' && p + 1 < n && src[p + 1] == b'"' {
                        let s = p;
                        p += 2;
                        while p < n {
                            if (p & 3) == 0 && p + 4 <= n {
                                let w = words[p >> 2];
                                if (swar_has_zero_byte(w ^ 0x2222_2222) | swar_has_zero_byte(w ^ 0x5C5C_5C5C)) == 0 {
                                    p += 4;
                                    continue;
                                }
                            }
                            if src[p] == b'\\' && p + 1 < n {
                                p += 2;
                            } else if src[p] == b'"' {
                                p += 1;
                                break;
                            } else {
                                p += 1;
                            }
                        }
                        chunk_toks.push((TOK_STRING, s as u32, (p - s) as u32, 0, 1));
                        continue;
                    }
                    let s = p;
                    p += 1;
                    while p < n && is_ident_cont(src[p]) {
                        p += 1;
                    }
                    let kind = classify_ident_or_kw_cpu(&src[s..p]);
                    let data = if kind == TOK_IDENT { fnv1a_32(&src[s..p]) } else { 0 };
                    chunk_toks.push((kind, s as u32, (p - s) as u32, data, 0));
                } else if is_digit(c) {
                    let s = p;
                    let (next_p, nkind, val) = scan_and_parse_num_cpu(src, s);
                    p = next_p;
                    chunk_toks.push((nkind, s as u32, (p - s) as u32, (val & 0xFFFF_FFFF) as u32, (val >> 32) as u32));
                } else if c == b'/' {
                    let c1 = if p + 1 < n { src[p + 1] } else { 0 };
                    if c1 == b'/' {
                        p += 2;
                        st = ST_LINE_CMT;
                    } else if c1 == b'*' {
                        p += 2;
                        st = ST_B1;
                    } else {
                        let (tk, tl) = if c1 == b'=' { (TOK_SLASH_EQ, 2) } else { (TOK_SLASH, 1) };
                        chunk_toks.push((tk, p as u32, tl as u32, 0, 0));
                        p += tl;
                    }
                } else if c == b'"' {
                    let s = p;
                    p += 1;
                    while p < n {
                        if (p & 3) == 0 && p + 4 <= n {
                            let w = words[p >> 2];
                            if (swar_has_zero_byte(w ^ 0x2222_2222) | swar_has_zero_byte(w ^ 0x5C5C_5C5C)) == 0 {
                                p += 4;
                                continue;
                            }
                        }
                        if src[p] == b'\\' && p + 1 < n {
                            p += 2;
                        } else if src[p] == b'"' {
                            p += 1;
                            break;
                        } else {
                            p += 1;
                        }
                    }
                    chunk_toks.push((TOK_STRING, s as u32, (p - s) as u32, 0, 0));
                } else if c == b'\'' {
                    let clen = match_char_len_sim(src, p);
                    let (tk, td) =
                        if clen >= 3 { (TOK_CHAR, decode_char_lit_cpu(src, p, clen)) } else { (TOK_APOSTROPHE, 0) };
                    chunk_toks.push((tk, p as u32, clen as u32, td, 0));
                    p += clen;
                } else if is_op_char_sim(c) {
                    let tl = match_op_len_sim(src, p);
                    // Reuse cpu_reference_lex on the slice for kind
                    let one = cpu_reference_lex(&src[p..p + tl]);
                    chunk_toks.push((one[0].0, p as u32, tl as u32, 0, 0));
                    p += tl;
                } else {
                    let one = cpu_reference_lex(&src[p..p + 1]);
                    chunk_toks.push((one[0].0, p as u32, 1, 0, 0));
                    p += 1;
                }
            }
            out.extend_from_slice(&chunk_toks);
        }
        out
    }

    #[test]
    fn test_swar_dfa16_fast_matches_dfa16_exactly() {
        let steps = [DFA_STEP_OTHER, DFA_STEP_SLASH, DFA_STEP_STAR, DFA_STEP_QUOTE, DFA_STEP_BSLASH, DFA_STEP_NEWLINE];
        for &s1 in &steps {
            assert_eq!(compose_dfa16_fast(DFA_IDENTITY, s1), compose_dfa16(DFA_IDENTITY, s1));
            for &s2 in &steps {
                let m1 = compose_dfa16(DFA_IDENTITY, s1);
                assert_eq!(compose_dfa16_fast(m1, s2), compose_dfa16(m1, s2));
            }
        }
    }

    #[test]
    fn test_chunk_boundary_sync_all_offsets_64b_and_256b() {
        let payloads = [
            "pub mod m { use a::b; trait T where Self: Sized { type X; } struct S<'a> { v: &'a i64 } \
             enum E { A, B } impl S<'_> { fn f(&self, ref x: i64) -> i64 { for i in 0..=9 { let _ = i as i64; } \
             match x { 0..5 => 1, _ => 2 } } } }",
            "let c = 'a'; let d = '\\n'; let e = '\\''; let f = '\\\\'; let g = '/'; let h = 'a'/'b'; \
             let arr = ['a','b','c','d','e','f','g','h','i','j','k','l']; /* ' */'z' // '\\n'y'\n \
             fn lt<'a,'b>(x: &'a str) -> &'b str { x }",
            "let esc = ['\\'','\\\\','\\n','\\t','\\r','\\0']; /*/ still comment */ /**/ a/==b /* c */==d",
            "a..=b..c.d::e:f=>g==h=i->j<<=k>>=l/==m/* c */==n\"escaped \\\" /* // string\"o",
            "/* outer /* mid /* deep */ mid */ outer */ // line comment\n\
             let very_long_identifier_spanning_over_seventy_bytes_across_chunk_boundary_0123456789 = 0x1_0000_0005;",
            "let bs = [b'a', b'>', b'\\n', b'\\'', b'\\\\', b'\\0']; let b = 'b'; let c = 'b'; if x == b'+' { y = b'-'; }",
            "let pi = 3.141592653589793; let eps = 1.5e-10f64; let big = 2.5E+3; let z = 0.005 + 1_000.5 + 1f64; \
             for i in 0..10 { let x = 0x1e-1 + t.0 + foo_e-1 + a+1.5e-2; }",
        ];

        for (pi, payload) in payloads.iter().enumerate() {
            // Test EVERY offset 0..=80 for 64-byte chunks (covers 56..=72 and beyond)
            for pad in 0..=80 {
                let mut src = " ".repeat(pad);
                src.push_str(payload);
                let expected = cpu_reference_lex(src.as_bytes());
                let got64 = sim_parallel_gpu_lex(src.as_bytes(), FAST_LEX_CHUNK_SIZE);
                assert_eq!(got64, expected, "64B mismatch payload={} pad={}", pi, pad);
            }
            // Test EVERY offset 248..=264 for 256-byte chunks
            for pad in 248..=264 {
                let mut src = " ".repeat(pad);
                src.push_str(payload);
                let expected = cpu_reference_lex(src.as_bytes());
                let got256 = sim_parallel_gpu_lex(src.as_bytes(), LEX_CHUNK_SIZE);
                assert_eq!(got256, expected, "256B mismatch payload={} pad={}", pi, pad);
            }
        }

        // Also test synthetic Rust corpus (~2000 LOC) for full-program parallel parity
        let (syn, _) = generate_synthetic_rust(2_000);
        let expected = cpu_reference_lex(syn.as_bytes());
        assert_eq!(sim_parallel_gpu_lex(syn.as_bytes(), FAST_LEX_CHUNK_SIZE), expected);
        assert_eq!(sim_parallel_gpu_lex(syn.as_bytes(), LEX_CHUNK_SIZE), expected);
    }

    #[test]
    fn test_float_literals_exact_ieee754_parity() {
        let cases = [
            "0.0",
            "0.5",
            "0.25",
            "0.125",
            "0.375",
            "0.005",
            "0.000000123456789",
            "1.0",
            "2.0",
            "3.141592653589793",
            "2.718281828459045",
            "1.4142135623730951",
            "0.1",
            "0.2",
            "0.3",
            "1e-5",
            "1e-10",
            "1e-100",
            "1e-308",
            "2.2250738585072014e-308",
            "5e-324",
            "1.7976931348623157e308",
            "1e308",
            "1e309",
            "1e-325",
            "1e22",
            "1e23",
            "9007199254740992.0",
            "9007199254740993.0",
            "1_000.5",
            "2.5E+3",
        ];
        for s in cases {
            let toks = cpu_reference_lex(s.as_bytes());
            assert_eq!(toks.len(), 1, "expected 1 float token for '{}', got {:?}", s, toks);
            assert_eq!(toks[0].0, TOK_FLOAT, "expected TOK_FLOAT for '{}'", s);
            let got_bits = (toks[0].3 as u64) | ((toks[0].4 as u64) << 32);
            let exp_bits = s.replace('_', "").parse::<f64>().unwrap().to_bits();
            assert_eq!(
                got_bits, exp_bits,
                "IEEE-754 bit mismatch for '{}': got {:#018x}, exp {:#018x}",
                s, got_bits, exp_bits
            );
        }

        // Verify non-floats stay TOK_INT / range / tuple field / hex
        let non_floats = cpu_reference_lex(b"0..10 0..=10 t.0 0x1e 1f64 0_f64");
        assert_eq!(non_floats[0].0, TOK_INT);
        assert_eq!(non_floats[1].0, TOK_DOT_DOT);
        assert_eq!(non_floats[2].0, TOK_INT);
        assert_eq!(non_floats[3].0, TOK_INT);
        assert_eq!(non_floats[4].0, TOK_DOT_DOT_EQ);
        assert_eq!(non_floats[5].0, TOK_INT);
        assert_eq!(non_floats[6].0, TOK_IDENT);
        assert_eq!(non_floats[7].0, TOK_DOT);
        assert_eq!(non_floats[8].0, TOK_INT);
        assert_eq!(non_floats[9].0, TOK_INT);
        assert_eq!(non_floats[9].3, 0x1e);
        assert_eq!(non_floats[10].0, TOK_FLOAT);
        assert_eq!((non_floats[10].3 as u64) | ((non_floats[10].4 as u64) << 32), 1.0f64.to_bits());
        assert_eq!(non_floats[11].0, TOK_FLOAT);
        assert_eq!((non_floats[11].3 as u64) | ((non_floats[11].4 as u64) << 32), 0.0f64.to_bits());

        // Verify nested tuple indexing `seg.1.0` does NOT get swallowed as float `1.0`, while `..1.0` stays float!
        let nested = cpu_reference_lex(b"seg.1.0 ..1.0");
        assert_eq!(nested.len(), 7, "unexpected tokens for 'seg.1.0 ..1.0': {:?}", nested);
        assert_eq!(nested[0].0, TOK_IDENT);
        assert_eq!(nested[1].0, TOK_DOT);
        assert_eq!(nested[2].0, TOK_INT);
        assert_eq!(nested[2].3, 1);
        assert_eq!(nested[3].0, TOK_DOT);
        assert_eq!(nested[4].0, TOK_INT);
        assert_eq!(nested[4].3, 0);
        assert_eq!(nested[5].0, TOK_DOT_DOT);
        assert_eq!(nested[6].0, TOK_FLOAT);
        assert_eq!((nested[6].3 as u64) | ((nested[6].4 as u64) << 32), 1.0f64.to_bits());
    }

    #[test]
    fn test_utf8_and_escape_char_literals_and_chunk_boundaries() {
        let src = "'é' '€' '🦀' '\\x7f' b'\\x0c' '\\u{1F980}' '\\u{03BB}' 'outer: loop { break 'outer; }";
        let toks = cpu_reference_lex(src.as_bytes());
        assert_eq!(toks[0].0, TOK_CHAR);
        assert_eq!(toks[0].3, 'é' as u32);
        assert_eq!(toks[1].0, TOK_CHAR);
        assert_eq!(toks[1].3, '€' as u32);
        assert_eq!(toks[2].0, TOK_CHAR);
        assert_eq!(toks[2].3, '🦀' as u32);
        assert_eq!(toks[3].0, TOK_CHAR);
        assert_eq!(toks[3].3, 0x7f);
        assert_eq!(toks[4].0, TOK_CHAR);
        assert_eq!(toks[4].3, 0x0c);
        assert_eq!(toks[5].0, TOK_CHAR);
        assert_eq!(toks[5].3, 0x1F980);
        assert_eq!(toks[6].0, TOK_CHAR);
        assert_eq!(toks[6].3, 0x03BB);
        assert_eq!(toks[7].0, TOK_APOSTROPHE);

        // Verify exact chunk-boundary sync at every offset across 64B and 256B boundaries
        for pad in 50..80usize {
            let mut s = " ".repeat(pad);
            s.push_str(src);
            let exp = cpu_reference_lex(s.as_bytes());
            assert_eq!(sim_parallel_gpu_lex(s.as_bytes(), FAST_LEX_CHUNK_SIZE), exp, "64B mismatch at pad={}", pad);
            assert_eq!(sim_parallel_gpu_lex(s.as_bytes(), LEX_CHUNK_SIZE), exp, "256B mismatch at pad={}", pad);
        }
    }

    #[test]
    fn test_byte_string_literals_and_chunk_boundaries() {
        let src = r#"let a = b"GET"; let b = b"hello\"world\\end\x00"; let long = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_extra"; let c = ab"not_byte";"#;
        let toks = cpu_reference_lex(src.as_bytes());
        // Check `b"GET"` -> TOK_STRING with hi32 = 1
        assert_eq!(toks[3].0, TOK_STRING);
        assert_eq!(toks[3].4, 1);
        assert_eq!(&src[toks[3].1 as usize..(toks[3].1 + toks[3].2) as usize], r#"b"GET""#);
        // Check escaped `b"..."` -> TOK_STRING with hi32 = 1
        assert_eq!(toks[8].0, TOK_STRING);
        assert_eq!(toks[8].4, 1);
        // Check `ab"not_byte"` -> TOK_IDENT("ab") followed by regular TOK_STRING(hi32 = 0)
        let n = toks.len();
        assert_eq!(toks[n - 3].0, TOK_IDENT);
        assert_eq!(toks[n - 2].0, TOK_STRING);
        assert_eq!(toks[n - 2].4, 0);

        // Verify exact chunk-boundary sync when `b` and `"` straddle 64B and 256B boundaries
        // (including both short and >64B multi-chunk byte strings!).
        for pad in 50..72usize {
            let mut s = " ".repeat(pad);
            s.push_str(src);
            let exp = cpu_reference_lex(s.as_bytes());
            assert_eq!(
                sim_parallel_gpu_lex(s.as_bytes(), FAST_LEX_CHUNK_SIZE),
                exp,
                "64B b\"...\" mismatch at pad={}",
                pad
            );
            assert_eq!(
                sim_parallel_gpu_lex(s.as_bytes(), LEX_CHUNK_SIZE),
                exp,
                "256B b\"...\" mismatch at pad={}",
                pad
            );
        }
        for pad in 244..264usize {
            let mut s = " ".repeat(pad);
            s.push_str(src);
            let exp = cpu_reference_lex(s.as_bytes());
            assert_eq!(
                sim_parallel_gpu_lex(s.as_bytes(), FAST_LEX_CHUNK_SIZE),
                exp,
                "64B(256) mismatch at pad={}",
                pad
            );
            assert_eq!(sim_parallel_gpu_lex(s.as_bytes(), LEX_CHUNK_SIZE), exp, "256B mismatch at pad={}", pad);
        }
    }
}
