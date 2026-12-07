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

#[inline]
fn parse_int_cpu(bytes: &[u8]) -> u64 {
    let mut val: u64 = 0;
    let mut i = 0usize;
    let mut base: u64 = 10;

    if bytes.len() >= 2 && bytes[0] == b'0' {
        match bytes[1] {
            b'x' | b'X' => {
                base = 16;
                i = 2;
            }
            b'b' | b'B' => {
                base = 2;
                i = 2;
            }
            b'o' | b'O' => {
                base = 8;
                i = 2;
            }
            _ => {}
        }
    }

    while i < bytes.len() {
        let c = bytes[i];
        i += 1;
        if c == b'_' {
            continue;
        }
        let d = if c.is_ascii_digit() {
            (c - b'0') as u64
        } else if base == 16 && (b'a'..=b'f').contains(&c) {
            (c - b'a') as u64 + 10
        } else if base == 16 && (b'A'..=b'F').contains(&c) {
            (c - b'A') as u64 + 10
        } else {
            break;
        };
        if d >= base {
            break;
        }
        val = val.wrapping_mul(base).wrapping_add(d);
    }
    val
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

        // Byte char literal (`b'x'`, `b'\n'`)
        if c == b'b' && p + 1 < n && src[p + 1] == b'\'' {
            if p + 4 < n && src[p + 2] == b'\\' && src[p + 4] == b'\'' {
                let val = decode_escape_cpu(src[p + 3]);
                out.push((TOK_CHAR, p as u32, 5, val, 0));
                p += 5;
                continue;
            } else if p + 3 < n && src[p + 2] != b'\'' && src[p + 2] != b'\\' && src[p + 3] == b'\'' {
                out.push((TOK_CHAR, p as u32, 4, src[p + 2] as u32, 0));
                p += 4;
                continue;
            }
        }

        // Char literal (`'x'`, `'\n'`) vs lifetime apostrophe (`'a`, `'static`)
        if c == b'\'' {
            if p + 3 < n && src[p + 1] == b'\\' && src[p + 3] == b'\'' {
                let val = decode_escape_cpu(src[p + 2]);
                out.push((TOK_CHAR, p as u32, 4, val, 0));
                p += 4;
            } else if p + 2 < n && src[p + 1] != b'\'' && src[p + 1] != b'\\' && src[p + 2] == b'\'' {
                out.push((TOK_CHAR, p as u32, 3, src[p + 1] as u32, 0));
                p += 3;
            } else {
                out.push((TOK_APOSTROPHE, p as u32, 1, 0, 0));
                p += 1;
            }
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

        // Integer literal
        if is_digit(c) {
            let start = p;
            p += 1;
            while p < n && is_ident_cont(src[p]) {
                p += 1;
            }
            let val = parse_int_cpu(&src[start..p]);
            out.push((TOK_INT, start as u32, (p - start) as u32, (val & 0xFFFF_FFFF) as u32, (val >> 32) as u32));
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
        if p + 3 < src.len() && src[p + 1] == b'\\' && src[p + 3] == b'\'' {
            4
        } else if p + 2 < src.len() && src[p + 1] != b'\'' && src[p + 1] != b'\\' && src[p + 2] == b'\'' {
            3
        } else {
            1
        }
    }

    fn sim_lex_sync_start(src: &[u8], cid: usize, start: usize, end: usize, mut st: u32) -> (usize, u32) {
        let mut p = start;
        if cid > 0 && p < end {
            if st == ST_NORM || st == ST_NORM_SLASH {
                let b_m1 = src[start - 1];
                let b_m2 = src[start - 2];
                let b_m3 = src[start - 3];
                let b_p0 = src[start];
                let b_p1 = if start + 1 < src.len() { src[start + 1] } else { 0 };
                let b_p2 = if start + 2 < src.len() { src[start + 2] } else { 0 };
                if (b_m1 == b'\'' || b_m2 == b'\'' || b_m3 == b'\'')
                    && (b_p0 == b'\'' || b_p1 == b'\'' || b_p2 == b'\'')
                {
                    let win = start - 64;
                    let mut safe = win;
                    let mut prev_c = src[win];
                    if prev_c == b'"' || prev_c == b'\n' {
                        safe = win + 1;
                    }
                    for i in 1..64usize {
                        let ci = src[win + i];
                        if ci == b'"' || ci == b'\n' {
                            safe = win + i + 1;
                        } else if prev_c != b'\'' && prev_c != b'\\' && ci != b'\'' {
                            safe = win + i;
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
                if is_ident_cont(prev) && is_ident_cont(cur) {
                    while p < end && is_ident_cont(src[p]) {
                        p += 1;
                    }
                } else if prev == b'b' && cur == b'\'' && !is_ident_cont(src[start - 2]) {
                    let clen = match_char_len_sim(src, p);
                    if clen >= 3 {
                        p += clen;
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
                            let td = if clen == 4 { decode_escape_cpu(src[p + 3]) } else { src[p + 2] as u32 };
                            chunk_toks.push((TOK_CHAR, p as u32, (1 + clen) as u32, td, 0));
                            p += 1 + clen;
                            continue;
                        }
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
                    p += 1;
                    while p < n && is_ident_cont(src[p]) {
                        p += 1;
                    }
                    let val = parse_int_cpu(&src[s..p]);
                    chunk_toks.push((
                        TOK_INT,
                        s as u32,
                        (p - s) as u32,
                        (val & 0xFFFF_FFFF) as u32,
                        (val >> 32) as u32,
                    ));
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
                    let (tk, td) = if clen == 4 {
                        (TOK_CHAR, decode_escape_cpu(src[p + 2]))
                    } else if clen == 3 {
                        (TOK_CHAR, src[p + 1] as u32)
                    } else {
                        (TOK_APOSTROPHE, 0)
                    };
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
}
