//! `rustc_lexer` (as published by rust-analyzer, `ra-ap-rustc_lexer`) driven the way `rustc_parse` drives it, as an
//! oracle for token boundaries and for error cases. Edition-independent: unknown prefixes lex as identifiers and
//! guarded string prefixes roll back to a single `#`.

use concorde_lex::error_code as ec;
use concorde_lex::{TokenFlags, TokenKind};
use ra_ap_rustc_lexer as rl;
use rl::{Base, DocStyle, FrontmatterAllowed, LiteralKind as LK, TokenKind as RK};

use super::canon::{CTok, set_joint_rule};

pub fn lex(src: &str) -> Vec<CTok> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    if src.starts_with('\u{feff}') {
        pos = 3;
    }
    if let Some(n) = rl::strip_shebang(&src[pos..]) {
        pos += n;
    }
    while pos < src.len() {
        let rest = &src[pos..];
        let tok = rl::tokenize(rest, FrontmatterAllowed::No).next().unwrap();
        let full_len = tok.len as usize;
        let mut len = full_len;
        let text = &rest[..full_len];
        let push = |kind: TokenKind| {
            let mut c = CTok::new(kind, pos, pos + full_len);
            c.punct = if kind == TokenKind::Punct { text.as_bytes()[0] } else { 0 };
            c
        };
        let tok_out: Option<CTok> = match tok.kind {
            RK::Whitespace | RK::LineComment { doc_style: None } => None,
            RK::BlockComment { doc_style: None, terminated: true } => None,
            RK::Frontmatter { .. } => None,
            RK::BlockComment { terminated: false, .. } => {
                let mut c = push(TokenKind::Error);
                c.err = ec::UNTERM_BLOCK_COMMENT;
                Some(c)
            }
            RK::LineComment { doc_style: Some(style) } => {
                let mut c = push(TokenKind::DocComment);
                if style == DocStyle::Inner {
                    c.flags |= TokenFlags::DOC_INNER;
                }
                Some(c)
            }
            RK::BlockComment { doc_style: Some(style), .. } => {
                let mut c = push(TokenKind::DocComment);
                c.flags |= TokenFlags::DOC_BLOCK;
                if style == DocStyle::Inner {
                    c.flags |= TokenFlags::DOC_INNER;
                }
                Some(c)
            }
            RK::Ident | RK::UnknownPrefix => {
                let mut c = push(TokenKind::Ident);
                c.name = Some(text.to_string());
                Some(c)
            }
            RK::RawIdent => {
                let mut c = push(TokenKind::Ident);
                c.flags |= TokenFlags::RAW;
                c.name = Some(text[2..].to_string());
                Some(c)
            }
            RK::InvalidIdent => {
                let mut c = push(TokenKind::Error);
                c.err = ec::BAD_IDENT;
                Some(c)
            }
            RK::UnknownPrefixLifetime => {
                let mut c = push(TokenKind::Lifetime);
                c.name = Some(text[1..].to_string());
                Some(c)
            }
            RK::RawLifetime => {
                let mut c = push(TokenKind::Lifetime);
                c.flags |= TokenFlags::RAW;
                c.name = Some(text[3..].to_string());
                Some(c)
            }
            RK::Lifetime { starts_with_number } => {
                if starts_with_number {
                    let mut c = push(TokenKind::Error);
                    c.err = ec::BAD_LIFETIME;
                    Some(c)
                } else {
                    let mut c = push(TokenKind::Lifetime);
                    c.name = Some(text[1..].to_string());
                    Some(c)
                }
            }
            RK::GuardedStrPrefix => {
                len = 1;
                Some(CTok { punct: b'#', ..CTok::new(TokenKind::Punct, pos, pos + 1) })
            }
            RK::Literal { kind, suffix_start } => Some(literal(kind, suffix_start as usize, text, pos)),
            RK::Unknown => {
                let mut c = push(TokenKind::Error);
                c.err = ec::UNKNOWN_CHAR;
                Some(c)
            }
            RK::Eof => break,
            other => {
                let kind = match other {
                    RK::OpenParen => TokenKind::OpenParen,
                    RK::CloseParen => TokenKind::CloseParen,
                    RK::OpenBracket => TokenKind::OpenBracket,
                    RK::CloseBracket => TokenKind::CloseBracket,
                    RK::OpenBrace => TokenKind::OpenBrace,
                    RK::CloseBrace => TokenKind::CloseBrace,
                    _ => TokenKind::Punct,
                };
                Some(push(kind))
            }
        };
        out.extend(tok_out);
        pos += len;
    }
    set_joint_rule(&mut out);
    out
}

fn literal(kind: LK, suffix_start: usize, text: &str, pos: usize) -> CTok {
    let hi = pos + text.len();
    let err = |code: u32| CTok { err: code, ..CTok::new(TokenKind::Error, pos, hi) };
    let suffix = || if suffix_start < text.len() { Some(text[suffix_start..].to_string()) } else { None };
    let ok = |kind: TokenKind| CTok { name: suffix(), ..CTok::new(kind, pos, hi) };
    match kind {
        LK::Int { base, empty_int } => {
            if empty_int {
                return err(ec::EMPTY_INT);
            }
            let b = match base {
                Base::Binary => 2,
                Base::Octal => 8,
                _ => 10,
            };
            if b != 10 && text[2..suffix_start].chars().any(|c| c != '_' && c.to_digit(10).is_none_or(|d| d >= b)) {
                return err(ec::BAD_DIGIT);
            }
            ok(TokenKind::LitInt)
        }
        LK::Float { base, empty_exponent } => {
            if empty_exponent {
                err(ec::EMPTY_EXPONENT)
            } else if base != Base::Decimal {
                err(ec::NONDECIMAL_FLOAT)
            } else {
                ok(TokenKind::LitFloat)
            }
        }
        LK::Char { terminated } => {
            if terminated {
                ok(TokenKind::LitChar)
            } else {
                err(ec::UNTERM_CHAR)
            }
        }
        LK::Byte { terminated } => {
            if terminated {
                ok(TokenKind::LitByte)
            } else {
                err(ec::UNTERM_CHAR)
            }
        }
        LK::Str { terminated } => {
            if terminated {
                ok(TokenKind::LitStr)
            } else {
                err(ec::UNTERM_STR)
            }
        }
        LK::ByteStr { terminated } => {
            if terminated {
                ok(TokenKind::LitByteStr)
            } else {
                err(ec::UNTERM_STR)
            }
        }
        LK::CStr { terminated } => {
            if terminated {
                ok(TokenKind::LitCStr)
            } else {
                err(ec::UNTERM_STR)
            }
        }
        LK::RawStr { n_hashes } => raw(n_hashes, 1, text, ok(TokenKind::LitRawStr), err(0)),
        LK::RawByteStr { n_hashes } => raw(n_hashes, 2, text, ok(TokenKind::LitRawByteStr), err(0)),
        LK::RawCStr { n_hashes } => raw(n_hashes, 2, text, ok(TokenKind::LitRawCStr), err(0)),
    }
}

fn raw(n_hashes: Option<u8>, prefix: u32, text: &str, good: CTok, mut bad: CTok) -> CTok {
    if n_hashes.is_some() {
        return good;
    }
    bad.err = match rl::validate_raw_str(text, prefix) {
        Err(rl::RawStrError::InvalidStarter { .. }) => ec::RAW_BAD_START,
        Err(rl::RawStrError::NoTerminator { .. }) => ec::UNTERM_RAW_STR,
        Err(rl::RawStrError::TooManyDelimiters { .. }) => ec::RAW_TOO_MANY_HASHES,
        Ok(()) => unreachable!("validate_raw_str accepted a raw string rustc_lexer rejected"),
    };
    bad
}
