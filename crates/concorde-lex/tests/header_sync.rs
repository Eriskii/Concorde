//! `shaders/token_defs.h` must agree with the Rust contract in `token.rs` and `sym.rs`.

use std::collections::HashMap;

use concorde_lex::{TOKEN_DEFS_METAL, TokenFlags, TokenKind, error_code, sym, token};

fn defines() -> HashMap<String, u32> {
    TOKEN_DEFS_METAL
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            (it.next() == Some("#define")).then_some(())?;
            let name = it.next()?.to_string();
            let value = it.next()?.trim_end_matches('u');
            let v = if let Some(h) = value.strip_prefix("0x") {
                u32::from_str_radix(h.trim_end_matches('u'), 16).ok()?
            } else {
                value.parse().ok()?
            };
            Some((name, v))
        })
        .collect()
}

fn screaming(camel: &str) -> String {
    let mut out = String::new();
    for (i, c) in camel.chars().enumerate() {
        if c.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

#[test]
fn token_kinds_flags_and_errors_match() {
    let d = defines();
    for v in 0..TokenKind::COUNT {
        let k = TokenKind::from_u8(v).unwrap();
        let name = format!("TK_{}", screaming(&format!("{k:?}")));
        assert_eq!(d.get(&name), Some(&(v as u32)), "{name}");
    }
    assert_eq!(d["TK_COUNT"], TokenKind::COUNT as u32);
    assert_eq!(d["TF_JOINT"], TokenFlags::JOINT as u32);
    assert_eq!(d["TF_RAW"], TokenFlags::RAW as u32);
    assert_eq!(d["TF_DOC_INNER"], TokenFlags::DOC_INNER as u32);
    assert_eq!(d["TF_DOC_BLOCK"], TokenFlags::DOC_BLOCK as u32);
    assert_eq!(d["TF_WEAK"], TokenFlags::WEAK as u32);
    assert_eq!(d["NO_SYM"], token::NO_SYM);
    for (name, v) in [
        ("UNKNOWN_CHAR", error_code::UNKNOWN_CHAR),
        ("UNTERM_BLOCK_COMMENT", error_code::UNTERM_BLOCK_COMMENT),
        ("UNTERM_STR", error_code::UNTERM_STR),
        ("UNTERM_CHAR", error_code::UNTERM_CHAR),
        ("UNTERM_RAW_STR", error_code::UNTERM_RAW_STR),
        ("RAW_BAD_START", error_code::RAW_BAD_START),
        ("RAW_TOO_MANY_HASHES", error_code::RAW_TOO_MANY_HASHES),
        ("EMPTY_INT", error_code::EMPTY_INT),
        ("EMPTY_EXPONENT", error_code::EMPTY_EXPONENT),
        ("BAD_DIGIT", error_code::BAD_DIGIT),
        ("NONDECIMAL_FLOAT", error_code::NONDECIMAL_FLOAT),
        ("BAD_LIFETIME", error_code::BAD_LIFETIME),
        ("BAD_IDENT", error_code::BAD_IDENT),
    ] {
        assert_eq!(d[&format!("LEX_ERR_{name}")], v, "{name}");
    }
}

#[test]
fn symbol_ids_match_sym_rs() {
    let d = defines();
    let rs = include_str!("../src/sym.rs");
    let body = rs.split("syms! {").nth(1).unwrap().split("\n}").next().unwrap();
    let mut n = 0;
    for part in body.split(',') {
        let Some((name, idx)) = part.split_once('=') else { continue };
        let name = name.trim();
        let idx: u32 = idx.trim().parse().unwrap();
        assert_eq!(d.get(&format!("SYM_{name}")), Some(&idx), "SYM_{name}");
        n += 1;
    }
    assert_eq!(n, sym::FIRST_DYNAMIC as usize);
    assert_eq!(d["SYM_FIRST_DYNAMIC"], sym::FIRST_DYNAMIC);
}
