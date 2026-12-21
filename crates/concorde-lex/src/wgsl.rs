//! WGSL ports of the lexer and interning libraries, with constant definitions derived from the Rust mirror
//! (`token.rs`, `sym.rs`, `stages.rs`). Registered into a `MetalContext` on non-Metal hosts.

use std::fmt::Write;

use crate::sym;
use crate::token::{error_code as ec, NO_SYM, TokenFlags as TF, TokenKind as K};
use crate::stages::RANGE;

fn consts() -> String {
    let mut s = String::new();
    let _ = writeln!(s, "// Generated from concorde-lex Rust constants; do not edit by hand.");
    for (name, v) in [
        ("TK_IDENT", K::Ident as u32),
        ("TK_LIFETIME", K::Lifetime as u32),
        ("TK_LIT_INT", K::LitInt as u32),
        ("TK_LIT_FLOAT", K::LitFloat as u32),
        ("TK_LIT_CHAR", K::LitChar as u32),
        ("TK_LIT_BYTE", K::LitByte as u32),
        ("TK_LIT_STR", K::LitStr as u32),
        ("TK_LIT_BYTE_STR", K::LitByteStr as u32),
        ("TK_LIT_C_STR", K::LitCStr as u32),
        ("TK_LIT_RAW_STR", K::LitRawStr as u32),
        ("TK_LIT_RAW_BYTE_STR", K::LitRawByteStr as u32),
        ("TK_LIT_RAW_C_STR", K::LitRawCStr as u32),
        ("TK_PUNCT", K::Punct as u32),
        ("TK_OPEN_PAREN", K::OpenParen as u32),
        ("TK_CLOSE_PAREN", K::CloseParen as u32),
        ("TK_OPEN_BRACKET", K::OpenBracket as u32),
        ("TK_CLOSE_BRACKET", K::CloseBracket as u32),
        ("TK_OPEN_BRACE", K::OpenBrace as u32),
        ("TK_CLOSE_BRACE", K::CloseBrace as u32),
        ("TK_DOC_COMMENT", K::DocComment as u32),
        ("TK_ERROR", K::Error as u32),
    ] {
        let _ = writeln!(s, "const {name}: u32 = {v}u;");
    }
    for (name, v) in [
        ("TF_JOINT", TF::JOINT as u32),
        ("TF_RAW", TF::RAW as u32),
        ("TF_DOC_INNER", TF::DOC_INNER as u32),
        ("TF_DOC_BLOCK", TF::DOC_BLOCK as u32),
        ("TF_WEAK", TF::WEAK as u32),
    ] {
        let _ = writeln!(s, "const {name}: u32 = {v}u;");
    }
    for (name, v) in [
        ("LEX_ERR_UNKNOWN_CHAR", ec::UNKNOWN_CHAR),
        ("LEX_ERR_UNTERM_BLOCK_COMMENT", ec::UNTERM_BLOCK_COMMENT),
        ("LEX_ERR_UNTERM_STR", ec::UNTERM_STR),
        ("LEX_ERR_UNTERM_CHAR", ec::UNTERM_CHAR),
        ("LEX_ERR_UNTERM_RAW_STR", ec::UNTERM_RAW_STR),
        ("LEX_ERR_RAW_BAD_START", ec::RAW_BAD_START),
        ("LEX_ERR_RAW_TOO_MANY_HASHES", ec::RAW_TOO_MANY_HASHES),
        ("LEX_ERR_EMPTY_INT", ec::EMPTY_INT),
        ("LEX_ERR_EMPTY_EXPONENT", ec::EMPTY_EXPONENT),
        ("LEX_ERR_BAD_DIGIT", ec::BAD_DIGIT),
        ("LEX_ERR_NONDECIMAL_FLOAT", ec::NONDECIMAL_FLOAT),
        ("LEX_ERR_BAD_LIFETIME", ec::BAD_LIFETIME),
        ("LEX_ERR_BAD_IDENT", ec::BAD_IDENT),
    ] {
        let _ = writeln!(s, "const {name}: u32 = {v}u;");
    }
    let _ = writeln!(s, "const NO_SYM: u32 = {NO_SYM}u;");
    let _ = writeln!(s, "const SYM_FIRST_DYNAMIC: u32 = {}u;", sym::FIRST_DYNAMIC);
    let _ = writeln!(s, "const RANGE: u32 = {RANGE}u;");
    let _ = writeln!(s, "const LEX_STATUS_FUEL: u32 = 4u;");
    s
}

fn lex_main_source(c: &str) -> String {
    format!(
        "{c}\n{}\n{}\n{}\n{}\n{}\n{}",
        include_str!("../wgsl/lex_main_head.wgsl"),
        include_str!("../wgsl/lex_util.wgsl"),
        include_str!("../wgsl/lex_scan.wgsl"),
        include_str!("../wgsl/lex_token.wgsl"),
        include_str!("../wgsl/lex_range.wgsl"),
        include_str!("../wgsl/lex_kernels.wgsl"),
    )
}

fn intern_source(c: &str, body: &str) -> String {
    format!("{c}\n{}\n{body}", include_str!("../wgsl/intern_consts.wgsl"))
}

/// `(kernel, WGSL source)` for every kernel in `LEX_KERNELS` and `INTERN_KERNELS`.
pub(crate) fn sources() -> Vec<(&'static str, String)> {
    let c = consts();
    vec![
        ("lex_main", lex_main_source(&c)),
        ("lex_scan_tg", format!("{c}\n{}", include_str!("../wgsl/lex_scan_tg.wgsl"))),
        ("lex_plan", format!("{c}\n{}", include_str!("../wgsl/lex_plan.wgsl"))),
        ("lex_tab_init", intern_source(&c, include_str!("../wgsl/lex_tab_init.wgsl"))),
        ("lex_preseed", intern_source(&c, include_str!("../wgsl/lex_preseed.wgsl"))),
        ("lex_intern_insert", intern_source(&c, include_str!("../wgsl/lex_intern_insert.wgsl"))),
        ("lex_rank_count", intern_source(&c, include_str!("../wgsl/lex_rank_count.wgsl"))),
        ("lex_rank_assign", intern_source(&c, include_str!("../wgsl/lex_rank_assign.wgsl"))),
        ("lex_intern_final", intern_source(&c, include_str!("../wgsl/lex_intern_final.wgsl"))),
    ]
}
