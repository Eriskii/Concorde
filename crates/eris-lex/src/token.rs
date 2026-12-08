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
}

/// `aux` value for a literal without a suffix.
pub const NO_SYM: u32 = u32::MAX;
