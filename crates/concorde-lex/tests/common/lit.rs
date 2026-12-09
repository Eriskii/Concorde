//! Literal classification for the `proc-macro2` oracle, via `syn`.

use concorde_lex::TokenKind;
use proc_macro2::Literal;

/// Kind and suffix of a literal token with source text `text`.
pub fn classify(lit: &Literal, text: &str) -> (TokenKind, Option<String>) {
    let parsed = syn::Lit::new(lit.clone());
    let suffix = |s: &str| if s.is_empty() { None } else { Some(s.to_string()) };
    match &parsed {
        syn::Lit::Str(l) => {
            (if text.starts_with('r') { TokenKind::LitRawStr } else { TokenKind::LitStr }, suffix(l.suffix()))
        }
        syn::Lit::ByteStr(l) => {
            (if text.starts_with("br") { TokenKind::LitRawByteStr } else { TokenKind::LitByteStr }, suffix(l.suffix()))
        }
        syn::Lit::CStr(l) => {
            (if text.starts_with("cr") { TokenKind::LitRawCStr } else { TokenKind::LitCStr }, suffix(l.suffix()))
        }
        syn::Lit::Byte(l) => (TokenKind::LitByte, suffix(l.suffix())),
        syn::Lit::Char(l) => (TokenKind::LitChar, suffix(l.suffix())),
        syn::Lit::Int(l) => (TokenKind::LitInt, suffix(l.suffix())),
        syn::Lit::Float(l) => (TokenKind::LitFloat, suffix(l.suffix())),
        _ => (TokenKind::Error, None),
    }
}
