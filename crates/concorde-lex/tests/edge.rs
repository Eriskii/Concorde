//! Targeted edge cases. Every case is lexed with several chunk sizes (tiny chunks force constructs to cross chunk
//! boundaries) and must match `rustc_lexer` exactly, errors included; the quirks the task names are also checked
//! against explicit expectations.

mod common;

use common::canon::{CTok, from_gpu};
use common::cmp::{Report, compare};
use common::{lex_chunked, pm2, refl};
use concorde_lex::TokenKind;

const CHUNKS: [u32; 6] = [1, 2, 3, 7, 64, 2048];

fn gpu(src: &str, chunk: u32) -> Vec<CTok> {
    let l = lex_chunked(src, chunk);
    from_gpu(&l.toks, &l.sym_text, &l.file_start, 0)
}

/// Lexes `src` at every chunk size, asserts agreement with `rustc_lexer`, and returns the tokens.
fn check(src: &str) -> Vec<CTok> {
    let reference = refl::lex(src);
    let mut first = None;
    for chunk in CHUNKS {
        let mine = gpu(src, chunk);
        let mut rep = Report::default();
        compare("case", src, &mine, &reference, &mut rep);
        assert_eq!(
            rep.disagreements(),
            0,
            "chunk {chunk}, source {src:?}: {:?}",
            rep.cats.iter().map(|(k, v)| (k, &v.examples)).collect::<Vec<_>>()
        );
        first.get_or_insert(mine);
    }
    // The CPU lexer has no chunks; it must agree with the oracle on the same input.
    let cpu = common::cpu::lex_cpu(src);
    let mine = from_gpu(&cpu.toks, &cpu.sym_text, &cpu.file_start, 0);
    let mut rep = Report::default();
    compare("case", src, &mine, &reference, &mut rep);
    assert_eq!(
        rep.disagreements(),
        0,
        "CPU lexer, source {src:?}: {:?}",
        rep.cats.iter().map(|(k, v)| (k, &v.examples)).collect::<Vec<_>>()
    );
    assert_eq!(mine, first.as_ref().unwrap().clone(), "CPU and GPU tokens differ for {src:?}");
    first.unwrap()
}

/// (kind, text) pairs of the tokens of `src`.
fn kinds(src: &str) -> Vec<(TokenKind, String)> {
    check(src).iter().map(|t| (t.kind, src[t.lo..t.hi].to_string())).collect()
}

fn texts(src: &str) -> Vec<String> {
    kinds(src).into_iter().map(|(_, t)| t).collect()
}

use TokenKind as K;

#[test]
fn numbers() {
    assert_eq!(kinds("1."), [(K::LitFloat, "1.".into())]);
    assert_eq!(texts("1..2"), ["1", ".", ".", "2"]);
    assert_eq!(texts("1.foo()"), ["1", ".", "foo", "(", ")"]);
    assert_eq!(kinds("x.0.1"), [(K::Ident, "x".into()), (K::Punct, ".".into()), (K::LitFloat, "0.1".into())]);
    assert_eq!(texts("x.0.1.2"), ["x", ".", "0.1", ".", "2"]);
    assert_eq!(kinds("1e+5f32"), [(K::LitFloat, "1e+5f32".into())]);
    assert_eq!(kinds("0x1f32"), [(K::LitInt, "0x1f32".into())]);
    assert_eq!(kinds("0b101u8"), [(K::LitInt, "0b101u8".into())]);
    assert_eq!(kinds("1_000usize"), [(K::LitInt, "1_000usize".into())]);
    assert_eq!(kinds("1.5e-3"), [(K::LitFloat, "1.5e-3".into())]);
    for s in [
        "0.", "0..1", "1.e5", "1__", "0x", "0b", "0o", "0b2", "0o8", "0b1e5", "1e", "1else", "0xzz", "0x1.5", "1.0e+",
        "0_", "00", "09.5", "1.2.3", "1._",
    ] {
        check(s);
    }
    assert_eq!(kinds("0x")[0].0, K::Error);
    assert_eq!(kinds("1e")[0].0, K::Error);
    assert_eq!(kinds("0b12")[0].0, K::Error);
}

#[test]
fn strings_and_raw_strings() {
    for s in [
        "\"\"",
        "\"a\\\"b\"",
        "\"\\\\\"",
        "\"abc",
        "b\"x\"y",
        "c\"x\"",
        "r\"x\"",
        "r#\"a\"b\"#",
        "r##\"a\"#\"##",
        "br#\"x\"#",
        "cr\"x\"",
        "r#\"x\"##",
        "r#\"x",
        "r#x",
        "r##x",
        "b\"unterminated",
        "r\"a\nb\"",
        "\"a\nb\"",
        "\"a\\\nb\"",
        "r#\"\n\n\"#x",
        "br",
        "r#",
        "r",
        "b",
        "\"\\",
        "\"\\\"",
        "r#\"\"#",
        "r###\"a\"##\"###",
        "c\"\"",
        "cr#\"\"#",
        "\"a\"suffix",
        "r\"a\"suffix",
        "\"a\"_",
        "b\"\"r\"x\"",
    ] {
        check(s);
    }
    assert_eq!(kinds("r#\"a\"b\"#"), [(K::LitRawStr, "r#\"a\"b\"#".into())]);
    assert_eq!(texts("r#\"x\"##"), ["r#\"x\"#", "#"]);
    assert_eq!(kinds("\"a\"suffix")[0].0, K::LitStr);
    let many = format!("r{}\"x\"{}", "#".repeat(256), "#".repeat(256));
    assert_eq!(check(&many)[0].err, concorde_lex::error_code::RAW_TOO_MANY_HASHES);
    let deep = format!("r{}\"a\"b\"#\"{}", "#".repeat(255), "#".repeat(255));
    check(&deep);
}

#[test]
fn chars_and_lifetimes() {
    for s in [
        "'a'",
        "'a",
        "'ab",
        "'ab'",
        "'\\n'",
        "'\\''",
        "'\\u{1F600}'",
        "'😀'",
        "'é'",
        "'a'b",
        "' '",
        "''",
        "'\\",
        "b'a'",
        "b'\\n'",
        "b'x",
        "'r#a",
        "'static",
        "'_",
        "'1",
        "'a#",
        "'",
        "'\n'",
        "'\\\nx'",
        "'a\n",
        "'/x",
        "b'",
        "'\\'",
        "'\\''a",
        "'日本'",
        "'日本",
        "'a'a'",
        "'r#a#",
        "'r#",
        "'r",
        "x'a'y",
        "<'a>",
        "&'a mut",
        "'a:'b",
        "''a",
        "'\u{2028}'",
        "' x'",
    ] {
        check(s);
    }
    assert_eq!(kinds("'a'"), [(K::LitChar, "'a'".into())]);
    assert_eq!(kinds("'a"), [(K::Lifetime, "'a".into())]);
    assert_eq!(kinds("'r#a")[0], (K::Lifetime, "'r#a".into()));
    assert_eq!(check("'r#a")[0].flags & concorde_lex::TokenFlags::RAW, concorde_lex::TokenFlags::RAW);
    assert_eq!(kinds("'1")[0].0, K::Error);
}

#[test]
fn identifiers() {
    for s in [
        "r#fn",
        "r#_",
        "_",
        "__x",
        "é",
        "日本",
        "r#é",
        "a😀",
        "😀",
        "r#r#",
        "r#1",
        "ℵ0",
        "a\u{200d}b",
        "x\u{0301}",
        "a b",
        "if",
        "r#if",
    ] {
        check(s);
    }
    let l = lex_chunked("_ r#fn fn _x", 2048);
    let aux: Vec<u32> = l.toks.iter().map(|t| t.aux).collect();
    assert_eq!(aux[0], concorde_lex::sym::UNDERSCORE);
    assert_eq!(aux[1], concorde_lex::sym::KW_FN);
    assert_eq!(aux[2], concorde_lex::sym::KW_FN);
    assert_eq!(l.toks[1].flags & concorde_lex::TokenFlags::RAW, concorde_lex::TokenFlags::RAW);
    assert_eq!(aux[3], concorde_lex::sym::FIRST_DYNAMIC);
    assert_eq!(kinds("a😀")[0].0, K::Error);
}

#[test]
fn comments() {
    for s in [
        "/* /* nested */ still */ x",
        "/* unterminated",
        "/**/",
        "/***/",
        "/** doc */",
        "/*! inner */",
        "//! inner",
        "/// outer",
        "//// not doc",
        "/// ",
        "/**",
        "//",
        "/*/ x */",
        "/* /*/ */ */ y",
        "/*/*/ x",
        "x /*",
        "/** a /** b */ c */ z",
        "///\n///\n",
        "/* a */*/",
        "/**/ /***/ /*!*/ /**x*/",
        "//!x\n//!y",
        "/*\n/*\n*/\n*/ a",
        "/* * / */",
        "/*****/",
        "/**\n*/",
        "////",
        "///x\r\n",
    ] {
        check(s);
    }
    assert_eq!(kinds("//// x").len(), 0);
    assert_eq!(kinds("/***/").len(), 0);
    assert_eq!(kinds("/**/").len(), 0);
    assert_eq!(kinds("/// x")[0].0, K::DocComment);
    assert_eq!(kinds("/** x */")[0].0, K::DocComment);
    assert_eq!(check("//! x")[0].flags, concorde_lex::TokenFlags::DOC_INNER);
    assert_eq!(check("/*! x */")[0].flags, concorde_lex::TokenFlags::DOC_INNER | concorde_lex::TokenFlags::DOC_BLOCK);
    assert_eq!(check("/** x */")[0].flags, concorde_lex::TokenFlags::DOC_BLOCK);
    assert_eq!(kinds("/* /* a */ b */ x"), [(K::Ident, "x".into())]);
    assert_eq!(kinds("/* a */ */"), [(K::Punct, "*".into()), (K::Punct, "/".into())]);
}

#[test]
fn shebang_and_bom() {
    for s in [
        "#!/usr/bin/env x\nfn main(){}",
        "#![allow(x)]",
        "#! [x]",
        "#!\n[x]",
        "#! /* c */ [x]",
        "#!",
        "#!x",
        "\u{feff}#!/bin/sh\nfn a(){}",
        "\u{feff}fn a(){}",
        " #!/bin/sh\nfn",
        "#!/bin/sh \"x\nfn a(){}",
        "#!/* \n */ [x]",
        "#!// c\n[x]",
        "#!/*",
        "#!/// doc\n[x]",
        "#!\r\n[x]",
        "#!/bin/sh /*\n*/ x",
    ] {
        check(s);
    }
    assert_eq!(texts("#!/usr/bin/env x\nfn"), ["fn"]);
    assert_eq!(texts("#![x]"), ["#", "!", "[", "x", "]"]);
    assert_eq!(texts("fn #!/x"), ["fn", "#", "!", "/", "x"]);
}

#[test]
fn puncts_and_joint() {
    for s in [
        "a<=b", "x>>=1", "a::b", "..=", "=>", "&&", "#[a]", "!=", " = =", "+ +", "=//c\n=", "=/*c*/=", "$x", "?", "@",
        "~", "-1", "a=-b", ";;;", "<-", "/ /", "/=", "*/", "a/**/b", "x=y", "=\"s\"", "='a'", "=1", "=(", "=a", "..",
        "...", "=r\"x\"",
    ] {
        check(s);
    }
    let l = lex_chunked("a<=b ==> c=/*x*/=d", 2048);
    let flags: Vec<(u8, u8)> = l.toks.iter().map(|t| (t.aux as u8, t.flags & 1)).collect();
    // `<` joint with `=`, `=` not joint with `b`; `==>` joint chain; `=`,`=` split by a comment are not joint.
    assert_eq!(flags[1], (b'<', 1));
    assert_eq!(flags[2], (b'=', 0));
    assert_eq!(flags[4], (b'=', 1));
    assert_eq!(flags[5], (b'=', 1));
    assert_eq!(flags[6], (b'>', 0));
    assert_eq!(flags[8], (b'=', 0));
}

#[test]
fn unknown_characters_and_whitespace() {
    for s in [
        "`",
        "\\",
        "\0",
        "a\u{1}b",
        "\u{feff}x",
        "a\u{7f}b",
        "a\u{85}b",
        "a\u{200e}b",
        "a\u{2028}b",
        "a\u{a0}b",
        "a\u{2003}b",
        "\u{3000}",
        "a\r\nb",
        "a\u{b}b\u{c}c",
        "é\u{301}",
        "\u{1F600}x",
        "x\u{1F600}",
        "'\u{1F600}'",
        "\"\u{1F600}\"",
        "\u{fffd}",
        "ab\u{200b}cd",
    ] {
        check(s);
    }
    assert_eq!(kinds("`")[0].0, K::Error);
    assert_eq!(texts("a\u{85}b"), ["a", "b"]);
    assert_eq!(texts("a\u{a0}b"), ["a", "\u{a0}", "b"]);
}

#[test]
fn files_are_independent() {
    let a = "\"unterminated\n/* also";
    let b = "fn main() {}";
    let l = common::lex_files_chunked(&[a.as_bytes(), b.as_bytes(), b"", b"/* x"], 4);
    let f0 = from_gpu(&l.toks, &l.sym_text, &l.file_start, 0);
    let f1 = from_gpu(&l.toks, &l.sym_text, &l.file_start, 1);
    let f3 = from_gpu(&l.toks, &l.sym_text, &l.file_start, 3);
    // The unterminated string swallows the rest of its file but nothing of the next one.
    assert_eq!(f0.len(), 1);
    assert_eq!(f0[0].kind, K::Error);
    assert_eq!(f0[0].hi, a.len());
    assert_eq!(f1.len(), 6);
    assert_eq!(f3.len(), 1);
    assert_eq!(f1[0].lo, 0);
    // Reference per file.
    for (i, src) in [a, b, "", "/* x"].iter().enumerate() {
        let mine = from_gpu(&l.toks, &l.sym_text, &l.file_start, i);
        assert_eq!(mine, refl::lex(src), "file {i}");
    }
}

#[test]
fn proc_macro2_agrees_on_valid_code() {
    let src = "//! crate doc\nuse std::{fmt, io}; /// item doc\nfn f<'a, T: 'a>(x: &'a T) -> u8 { let c = 'x'; let b = b'\\n'; let s = r#\"raw \"q\"\"#; let n = 1_000u32 + 0xffu32 as u32; x.0.1; 1..2; a >>= b; '\\u{41}'; r#try(); b\"by\"; c\"cs\"; 1.5e3f64; 2. }\n";
    let l = lex_chunked(src, 16);
    let mine = from_gpu(&l.toks, &l.sym_text, &l.file_start, 0);
    let mut toks = pm2::tokens(src).ok().expect("proc-macro2 accepts");
    for t in &mut toks {
        if t.tok.kind == K::DocComment {
            t.tok.name = None;
        }
    }
    let oracle: Vec<CTok> = toks.into_iter().map(|t| t.tok).collect();
    let mut rep = Report::default();
    compare("pm2", src, &mine, &oracle, &mut rep);
    assert_eq!(rep.disagreements(), 0, "{:?}", rep.cats.keys().collect::<Vec<_>>());
}
