//! The generated header every concorde-syntax shader library starts with: token contract, classes, limits.

use crate::classes;
use concorde_lex::{TokenFlags, TokenKind};

/// Marker for "no index" in `u32` index buffers (`tree_match`, node parents, ...).
pub const NONE: u32 = u32::MAX;

/// Header text prepended to every library: `#include`s plus all shared constants.
pub fn header() -> String {
    let mut s = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    s.push_str(&format!("#define NONE {NONE}u\n"));
    let kinds = [
        ("IDENT", TokenKind::Ident),
        ("LIFETIME", TokenKind::Lifetime),
        ("LIT_INT", TokenKind::LitInt),
        ("LIT_FLOAT", TokenKind::LitFloat),
        ("LIT_CHAR", TokenKind::LitChar),
        ("LIT_BYTE", TokenKind::LitByte),
        ("LIT_STR", TokenKind::LitStr),
        ("LIT_BYTE_STR", TokenKind::LitByteStr),
        ("LIT_C_STR", TokenKind::LitCStr),
        ("LIT_RAW_STR", TokenKind::LitRawStr),
        ("LIT_RAW_BYTE_STR", TokenKind::LitRawByteStr),
        ("LIT_RAW_C_STR", TokenKind::LitRawCStr),
        ("PUNCT", TokenKind::Punct),
        ("OPEN_PAREN", TokenKind::OpenParen),
        ("CLOSE_PAREN", TokenKind::CloseParen),
        ("OPEN_BRACKET", TokenKind::OpenBracket),
        ("CLOSE_BRACKET", TokenKind::CloseBracket),
        ("OPEN_BRACE", TokenKind::OpenBrace),
        ("CLOSE_BRACE", TokenKind::CloseBrace),
        ("DOC_COMMENT", TokenKind::DocComment),
        ("ERROR", TokenKind::Error),
    ];
    for (name, k) in kinds {
        s.push_str(&format!("#define TK_{name} {}u\n", k as u8));
    }
    s.push_str(&format!("#define TF_JOINT {}u\n#define TF_RAW {}u\n", TokenFlags::JOINT, TokenFlags::RAW));
    s.push_str(&format!("#define TF_DOC_INNER {}u\n#define TF_WEAK {}u\n", TokenFlags::DOC_INNER, TokenFlags::WEAK));
    let (reuse, pin, k) = (concorde_lex::sym::S_REUSE, concorde_lex::sym::S_PIN, concorde_lex::sym::S_K);
    s.push_str(&format!("#define SYM_S_REUSE {reuse}u\n#define SYM_S_PIN {pin}u\n#define SYM_S_K {k}u\n"));
    s.push_str(&classes::msl_defs());
    s
}
