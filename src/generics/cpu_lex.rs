//! Reference CPU Rust lexer for differential GPU monomorphizer & unit tests.

use crate::bytecode::*;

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
