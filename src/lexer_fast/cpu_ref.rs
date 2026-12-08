//! Pure-CPU reference lexer (exact 1:1 spec parity with `src/shaders/lexer/*.metal`) and GPU differential verification.

use super::cpu_num::{decode_char_lit_cpu, match_char_len_cpu, scan_and_parse_num_cpu};
use super::{FastLexOutput, lex_fast, lex_legacy};
use crate::bench::generate_synthetic_rust;
use crate::bytecode::*;
use crate::metal::MetalContext;

// =============================================================================
// PURE-CPU REFERENCE LEXER (EXACT 1:1 SPEC PARITY WITH `lexer.metal`)
// =============================================================================

#[inline]
pub(super) fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
pub(super) fn is_alpha(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
pub(super) fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

#[inline]
pub(super) fn is_ident_cont(b: u8) -> bool {
    is_alpha(b) || is_digit(b)
}

#[inline]
pub(super) fn classify_ident_or_kw_cpu(bytes: &[u8]) -> u32 {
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
