//! API behaviour: symbol ids, determinism across chunk sizes, degenerate inputs and the overflow report.

mod common;

use common::{Lexed, lex_files, lex_files_chunked};
use concorde_lex::{TokenKind, sym};

fn summary(l: &Lexed) -> Vec<(TokenKind, u8, u32, u32, u32)> {
    l.toks.iter().map(|t| (t.kind, t.flags, t.lo, t.hi, t.aux)).collect()
}

#[test]
fn symbol_ids_follow_first_occurrence() {
    if common::gpu_lexer_gated() {
        return;
    }
    let l = lex_files(&[b"zeta fn alpha zeta 'beta beta 1u8 2u8 3zz alpha r#fn self"]);
    let aux: Vec<u32> = l.toks.iter().map(|t| t.aux).collect();
    let f = sym::FIRST_DYNAMIC;
    // zeta alpha beta zz get FIRST_DYNAMIC + 0..4 by first occurrence; keywords and `u8` keep their fixed ids.
    assert_eq!(&aux[..5], &[f, sym::KW_FN, f + 1, f, f + 2]);
    assert_eq!(aux[5], f + 2);
    assert_eq!(aux[6], sym::S_U8);
    assert_eq!(aux[7], sym::S_U8);
    assert_eq!(aux[8], f + 3);
    assert_eq!(l.sym(f), "zeta");
    assert_eq!(l.sym(f + 3), "zz");
    assert_eq!(l.sym(sym::KW_SELF_LOWER), "self");
    assert_eq!(l.sym(sym::KW_WHILE), "while");
    assert_eq!(l.out.symbol_count(), f as usize + 4);
    // `fn` occurs in the source, so its span points at the first occurrence; `while` never does.
    assert_eq!(l.out.sym_lo.as_slice()[sym::KW_FN as usize], 5);
    assert_eq!(l.out.sym_lo.as_slice()[sym::KW_WHILE as usize], u32::MAX);
}

#[test]
fn same_output_for_every_chunk_size() {
    let src = "//! doc\nfn main() {\n    let s = \"multi\nline\"; /* block\n /* nested */ */ let r = r##\"a\n\"#\"##;\n    'a: loop { break 'a; }\n}\n";
    let reference = summary(&lex_files_chunked(&[src.as_bytes()], 2048));
    for chunk in [1, 2, 3, 5, 8, 13, 21, 64, 256] {
        assert_eq!(summary(&lex_files_chunked(&[src.as_bytes()], chunk)), reference, "chunk {chunk}");
    }
}

#[test]
fn degenerate_inputs() {
    if common::gpu_lexer_gated() {
        return;
    }
    let l = lex_files(&[]);
    assert_eq!(l.toks.len(), 0);
    let l = lex_files(&[b""]);
    assert_eq!(l.toks.len(), 0);
    let l = lex_files(&[b"", b"", b""]);
    assert_eq!(l.toks.len(), 0);
    let l = lex_files(&[b"\n\n\n   \t\r\n"]);
    assert_eq!(l.toks.len(), 0);
    let l = lex_files(&[b"x", b"", b"y", b"\n", b"z"]);
    assert_eq!(l.toks.len(), 3);
    assert_eq!(l.out.symbol_count(), sym::FIRST_DYNAMIC as usize + 3);
}

#[test]
fn many_chunks_cross_a_long_line() {
    // A single 200 KB line (no newline to cut at) and a 200 KB comment spanning thousands of chunks.
    let long_line = "a + ".repeat(50_000);
    let l = lex_files_chunked(&[long_line.as_bytes()], 64);
    assert_eq!(l.toks.len(), 100_000);
    let comment = format!("/* {} */ x", "word ".repeat(40_000));
    let l = lex_files_chunked(&[comment.as_bytes()], 16);
    assert_eq!(l.toks.len(), 1);
    let big_str = format!("\"{}\" y", "line\n".repeat(30_000));
    let l = lex_files_chunked(&[big_str.as_bytes()], 16);
    assert_eq!(l.toks.len(), 2);
    assert_eq!(l.toks[0].kind, TokenKind::LitStr);
}

#[test]
fn symbol_table_overflow_is_reported() {
    if common::gpu_lexer_gated() {
        return;
    }
    let src: String = (0..3600).map(|i| format!("a{i} ")).collect();
    let l = {
        // `lex_files` unwraps `check()`; do the lexing by hand here.
        common::with_gpu(2048, |ctx, lexer| {
            let buf = ctx.upload_slice(src.as_bytes()).unwrap();
            let batch = ctx.begin_batch().unwrap();
            let out = lexer.encode(ctx, &batch, &buf, &[0, src.len() as u32]).unwrap();
            batch.commit_and_wait().unwrap();
            out.check().map(|_| ())
        })
    };
    let err = l.unwrap_err();
    assert!(err.contains("symbol table"), "{err}");
}

#[test]
fn token_overflow_is_reported_and_blocking_lex_retries() {
    if common::gpu_lexer_gated() {
        return;
    }
    // Dense input: one token per byte, far over the default capacity of one token per four bytes.
    let src = ";".repeat(50_000);
    let err = common::with_gpu(2048, |ctx, lexer| {
        let buf = ctx.upload_slice(src.as_bytes()).unwrap();
        let batch = ctx.begin_batch().unwrap();
        let out = lexer.encode(ctx, &batch, &buf, &[0, src.len() as u32]).unwrap();
        batch.commit_and_wait().unwrap();
        assert_eq!(out.token_overflow(), Some(50_000));
        out.check().unwrap_err()
    });
    assert!(err.contains("token buffer"), "{err}");
    // `lex_files` goes through `lex_blocking`, which grows the limits and reruns.
    let l = lex_files(&[src.as_bytes()]);
    assert_eq!(l.toks.len(), 50_000);
    assert!(l.toks.iter().all(|t| t.kind == TokenKind::Punct));
}
