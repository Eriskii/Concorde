//! The token contract shared by the lexer and every later stage. Mirrored for shaders in `shaders/token_defs.h`.

/// Kind of one token. Whitespace and plain comments produce no token.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TokenKind {
    Ident = 0,
    Lifetime = 1,
    LitInt = 2,
    LitFloat = 3,
    LitChar = 4,
    LitByte = 5,
    LitStr = 6,
    LitByteStr = 7,
    LitCStr = 8,
    LitRawStr = 9,
    LitRawByteStr = 10,
    LitRawCStr = 11,
    Punct = 12,
    OpenParen = 13,
    CloseParen = 14,
    OpenBracket = 15,
    CloseBracket = 16,
    OpenBrace = 17,
    CloseBrace = 18,
    DocComment = 19,
    Error = 20,
}

impl TokenKind {
    pub const COUNT: u8 = 21;

    pub fn from_u8(v: u8) -> Option<Self> {
        if v < Self::COUNT {
            // SAFETY: `TokenKind` is `repr(u8)` with contiguous discriminants `0..COUNT`.
            Some(unsafe { std::mem::transmute::<u8, TokenKind>(v) })
        } else {
            None
        }
    }
}

/// Bit flags in the per-token `flags` byte.
pub struct TokenFlags;

impl TokenFlags {
    /// Punct immediately followed by another punct (no whitespace), as in `proc_macro::Spacing::Joint`.
    pub const JOINT: u8 = 1 << 0;
    /// Raw identifier `r#foo` or raw lifetime `'r#foo`.
    pub const RAW: u8 = 1 << 1;
    /// Doc comment is inner (`//!`, `/*!`) rather than outer (`///`, `/**`).
    pub const DOC_INNER: u8 = 1 << 2;
    /// Doc comment is a block comment (`/** */`, `/*! */`) rather than a line comment.
    pub const DOC_BLOCK: u8 = 1 << 3;
    /// An identifier that is a keyword in later editions but a plain identifier in its own: `async`, `await`, `dyn`
    /// and `try` written in a 2015 crate, `gen` before 2024 (rustc decides by the edition of the token's span). Set by
    /// [`mark_edition`] after lexing; macro expansion copies it with the token, as rustc keeps the span. Bit 4 is the
    /// expander's `F_INVIS`.
    pub const WEAK: u8 = 1 << 5;
}

/// Sets [`TokenFlags::WEAK`] on the edition-dependent keywords among `kind`/`flags`/`aux` (tokens lexed from a file of
/// a crate of `edition`): in 2015 `async`, `await`, `dyn`, `try` and `gen` are identifiers, in 2018 and 2021 `gen`.
/// Raw identifiers are identifiers anyway and are left alone. Nothing to do from 2024 on.
pub fn mark_edition(kind: &[u8], flags: &mut [u8], aux: &[u32], edition: u16) {
    use crate::sym;
    if edition >= 2024 {
        return;
    }
    let old = edition < 2018;
    let n = kind.len().min(flags.len()).min(aux.len());
    for i in 0..n {
        let a = aux[i];
        if a > sym::KW_TRY || kind[i] != TokenKind::Ident as u8 || flags[i] & TokenFlags::RAW != 0 {
            continue;
        }
        let weak = a == sym::KW_GEN
            || (old && (a == sym::KW_ASYNC || a == sym::KW_AWAIT || a == sym::KW_DYN || a == sym::KW_TRY));
        if weak {
            flags[i] |= TokenFlags::WEAK;
        }
    }
}

/// `aux` value for a literal without a suffix.
pub const NO_SYM: u32 = u32::MAX;

/// Values of `aux` for `TokenKind::Error` tokens. An error token spans the text `rustc_lexer` would have lexed as
/// one token. Mirrored in `shaders/token_defs.h` as `LEX_ERR_*`.
pub mod error_code {
    /// A character that starts no token.
    pub const UNKNOWN_CHAR: u32 = 1;
    pub const UNTERM_BLOCK_COMMENT: u32 = 2;
    /// `"..."`, `b"..."` or `c"..."` without a closing quote.
    pub const UNTERM_STR: u32 = 3;
    /// `'...'` or `b'...'` without a closing quote.
    pub const UNTERM_CHAR: u32 = 4;
    /// A raw string without a terminator carrying the right number of hashes.
    pub const UNTERM_RAW_STR: u32 = 5;
    /// `r#` or `r##` followed by something other than a quote (the offending character is part of the token).
    pub const RAW_BAD_START: u32 = 6;
    pub const RAW_TOO_MANY_HASHES: u32 = 7;
    /// `0x`, `0b` or `0o` without digits.
    pub const EMPTY_INT: u32 = 8;
    /// `1e` or `1.0e+` without exponent digits.
    pub const EMPTY_EXPONENT: u32 = 9;
    /// A digit out of range for a binary or octal literal.
    pub const BAD_DIGIT: u32 = 10;
    /// A hexadecimal, octal or binary float such as `0x1.0`.
    pub const NONDECIMAL_FLOAT: u32 = 11;
    /// `'1` or an emoji in a lifetime.
    pub const BAD_LIFETIME: u32 = 12;
    /// An emoji in an identifier.
    pub const BAD_IDENT: u32 = 13;
}
