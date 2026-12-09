//! A canonical token form that the GPU output and both oracles are converted to before comparing.

use concorde_lex::{TokenFlags, TokenKind};

use super::Tok;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CTok {
    pub kind: TokenKind,
    /// Byte range within the file.
    pub lo: usize,
    pub hi: usize,
    /// RAW, DOC_INNER, DOC_BLOCK bits only (JOINT is kept in `joint`).
    pub flags: u8,
    /// Ident/Lifetime: symbol text. Literals: suffix text, if any.
    pub name: Option<String>,
    /// Error token code (0 otherwise).
    pub err: u32,
    /// Punct: the character.
    pub punct: u8,
    /// Punct: JOINT under the rustc rule (next token starts right after and is a punct).
    pub joint: bool,
}

pub const KEEP_FLAGS: u8 = TokenFlags::RAW | TokenFlags::DOC_INNER | TokenFlags::DOC_BLOCK;

impl CTok {
    pub fn new(kind: TokenKind, lo: usize, hi: usize) -> Self {
        Self { kind, lo, hi, flags: 0, name: None, err: 0, punct: 0, joint: false }
    }
}

/// Sets `joint` on every punct that is immediately followed by another punct token.
pub fn set_joint_rule(toks: &mut [CTok]) {
    for i in 0..toks.len() {
        let next_is_adjacent_punct = toks.get(i + 1).is_some_and(|n| n.kind == TokenKind::Punct && n.lo == toks[i].hi);
        toks[i].joint = toks[i].kind == TokenKind::Punct && next_is_adjacent_punct;
    }
}

/// The GPU's tokens of file `f`, in canonical form with offsets relative to the file start.
pub fn from_gpu(toks: &[Tok], sym_text: &[Vec<u8>], file_start: &[u32], f: usize) -> Vec<CTok> {
    let base = file_start[f];
    let end = file_start[f + 1];
    let first = toks.partition_point(|t| t.lo < base);
    let last = toks.partition_point(|t| t.lo < end);
    let sym = |id: u32| String::from_utf8_lossy(&sym_text[id as usize]).into_owned();
    toks[first..last]
        .iter()
        .map(|t| {
            let mut c = CTok::new(t.kind, (t.lo - base) as usize, (t.hi - base) as usize);
            c.flags = t.flags & KEEP_FLAGS;
            match t.kind {
                TokenKind::Ident | TokenKind::Lifetime => c.name = Some(sym(t.aux)),
                TokenKind::LitInt
                | TokenKind::LitFloat
                | TokenKind::LitChar
                | TokenKind::LitByte
                | TokenKind::LitStr
                | TokenKind::LitByteStr
                | TokenKind::LitCStr
                | TokenKind::LitRawStr
                | TokenKind::LitRawByteStr
                | TokenKind::LitRawCStr => {
                    if t.aux != concorde_lex::token::NO_SYM {
                        c.name = Some(sym(t.aux));
                    }
                }
                TokenKind::Punct => {
                    c.punct = t.aux as u8;
                    c.joint = t.flags & TokenFlags::JOINT != 0;
                }
                TokenKind::Error => c.err = t.aux,
                _ => {}
            }
            c
        })
        .collect()
}
