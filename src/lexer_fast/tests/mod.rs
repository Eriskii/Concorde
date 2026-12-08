//! Unit tests for Rust lexing, SWAR DFA composition, chunk boundaries, IEEE-754 floats, and byte strings.

mod dfa_sim;

use super::*;
use crate::bench::generate_synthetic_rust;
use dfa_sim::*;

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
        TOK_KW_LET, TOK_IDENT, TOK_EQ, TOK_INT, TOK_SEMI, TOK_KW_LET, TOK_IDENT, TOK_EQ, TOK_INT, TOK_SEMI, TOK_KW_LET,
        TOK_IDENT, TOK_EQ, TOK_INT, TOK_SEMI,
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
        assert_eq!(sim_parallel_gpu_lex(s.as_bytes(), LEX_CHUNK_SIZE), exp, "256B b\"...\" mismatch at pad={}", pad);
    }
    for pad in 244..264usize {
        let mut s = " ".repeat(pad);
        s.push_str(src);
        let exp = cpu_reference_lex(s.as_bytes());
        assert_eq!(sim_parallel_gpu_lex(s.as_bytes(), FAST_LEX_CHUNK_SIZE), exp, "64B(256) mismatch at pad={}", pad);
        assert_eq!(sim_parallel_gpu_lex(s.as_bytes(), LEX_CHUNK_SIZE), exp, "256B mismatch at pad={}", pad);
    }
}
