//! One token of `rustc_lexer`'s `advance_token`, starting in a clean state at byte `p`: a port of
//! `shaders/lex_token.metal` for a file lexed in one piece.

use super::cls::{C_IDENT, C_IDENT_RBC, CLASS, Src, is_digit, ucls, ws_cp};
use super::scan::Scan;
use crate::token::{NO_SYM, TokenFlags as TF, TokenKind as K, error_code as ec};

pub const K_SKIP: u8 = 250; // whitespace or plain comment: no token

pub const IDENT: u8 = K::Ident as u8;
pub const LIFETIME: u8 = K::Lifetime as u8;
pub const LIT_INT: u8 = K::LitInt as u8;
pub const LIT_FLOAT: u8 = K::LitFloat as u8;
pub const LIT_CHAR: u8 = K::LitChar as u8;
pub const LIT_BYTE: u8 = K::LitByte as u8;
pub const LIT_STR: u8 = K::LitStr as u8;
pub const LIT_BYTE_STR: u8 = K::LitByteStr as u8;
pub const LIT_C_STR: u8 = K::LitCStr as u8;
pub const LIT_RAW_STR: u8 = K::LitRawStr as u8;
pub const LIT_RAW_BYTE_STR: u8 = K::LitRawByteStr as u8;
pub const LIT_RAW_C_STR: u8 = K::LitRawCStr as u8;
pub const PUNCT: u8 = K::Punct as u8;
pub const OPEN_PAREN: u8 = K::OpenParen as u8;
pub const DOC_COMMENT: u8 = K::DocComment as u8;
pub const ERROR: u8 = K::Error as u8;

/// A lexed token before interning. `aux` is the name start for Ident and Lifetime, the suffix start or `NO_SYM`
/// for literals, the character for puncts and delimiters, the error code for errors.
#[derive(Clone, Copy)]
pub struct T {
    pub kind: u8,
    pub flags: u8,
    pub end: u32,
    pub aux: u32,
}

#[inline(always)]
pub fn mk(kind: u8, end: usize, flags: u32, aux: u32) -> T {
    T { kind, flags: flags as u8, end: end as u32, aux }
}

#[inline(always)]
pub(super) fn mk_err(code: u32, end: usize) -> T {
    mk(ERROR, end, 0, code)
}

const fn ch(c: u8) -> u32 {
    c as u32
}

impl Src<'_> {
    /// A literal ending at `qend` (just past its closing delimiter), plus an optional suffix identifier.
    fn lit_tok(&self, kind: u8, qend: usize) -> T {
        let se = self.eat_identifier(qend);
        mk(kind, se, 0, if se > qend { qend as u32 } else { NO_SYM })
    }

    fn str_tok(&self, kind: u8, r: Scan) -> T {
        if r.done { self.lit_tok(kind, r.pos) } else { mk_err(ec::UNTERM_STR, r.pos) }
    }

    fn char_tok(&self, kind: u8, r: Scan) -> T {
        if r.done { self.lit_tok(kind, r.pos) } else { mk_err(ec::UNTERM_CHAR, r.pos) }
    }

    pub fn lex_ws(&self, p: usize) -> T {
        let mut i = p;
        while i < self.fe {
            let c = self.at(i);
            if CLASS[c as usize] == super::cls::C_WS {
                i = super::simd::skip_ws(self.b, i, self.fe);
            } else if c >= 0x80 {
                let (cp, l) = self.dec(i);
                if !ws_cp(cp) {
                    break;
                }
                i += l;
            } else {
                break;
            }
        }
        mk(K_SKIP, i, 0, 0)
    }

    /// Identifier starting at `p` (its first character is an id_start), name starting at `name_lo`.
    pub fn lex_ident(&self, p: usize, name_lo: usize, flags: u32) -> T {
        let i = self.eat_id_cont(p + self.clen(p));
        if self.emoji_at(i) {
            return mk_err(ec::BAD_IDENT, self.eat_id_or_emoji(i));
        }
        mk(IDENT, i, flags, name_lo as u32)
    }

    fn lex_line_comment(&self, p: usize) -> T {
        let c2 = self.rd(p + 2);
        let doc = c2 == ch(b'!') || (c2 == ch(b'/') && self.rd(p + 3) != ch(b'/'));
        let i = super::simd::find2(self.b, p + 2, self.fe, b'\n', b'\n');
        if !doc {
            return mk(K_SKIP, i, 0, 0);
        }
        mk(DOC_COMMENT, i, if c2 == ch(b'!') { TF::DOC_INNER as u32 } else { 0 }, 0)
    }

    fn lex_block_comment(&self, p: usize) -> T {
        let (f, f2) = (self.rd(p + 2), self.rd(p + 3));
        let mut flags = 0;
        let mut doc = false;
        if f == ch(b'!') {
            doc = true;
            flags = (TF::DOC_INNER | TF::DOC_BLOCK) as u32;
        } else if f == ch(b'*') && f2 != ch(b'*') && f2 != ch(b'/') {
            doc = true;
            flags = TF::DOC_BLOCK as u32;
        }
        let r = self.scan_block(p + 2, 1);
        if !r.done {
            return mk_err(ec::UNTERM_BLOCK_COMMENT, r.pos);
        }
        if doc { mk(DOC_COMMENT, r.pos, flags, 0) } else { mk(K_SKIP, r.pos, 0, 0) }
    }

    /// `r`, `br` or `cr` followed by hashes and a quote. `i0` is the position after the `r`.
    fn lex_raw_string(&self, i0: usize, kind: u8) -> T {
        let mut i = i0;
        let mut n = 0u32;
        while self.rd(i) == ch(b'#') {
            n += 1;
            i += 1;
        }
        if i < self.fe && self.at(i) == b'"' {
            let r = self.scan_raw(i + 1, n);
            if !r.done {
                return mk_err(ec::UNTERM_RAW_STR, r.pos);
            }
            if r.cnt > 255 {
                return mk_err(ec::RAW_TOO_MANY_HASHES, r.pos);
            }
            return self.lit_tok(kind, r.pos);
        }
        mk_err(ec::RAW_BAD_START, if i < self.fe { i + self.clen(i) } else { self.fe })
    }

    /// A quote that is not a lifetime: a character literal. `kind` is `LIT_CHAR` or `LIT_BYTE`; `i` follows it.
    fn lex_char_lit(&self, kind: u8, i: usize) -> T {
        self.char_tok(kind, self.scan_char(i))
    }

    fn lex_quote(&self, p: usize) -> T {
        let i = p + 1;
        let l1 = self.clen(i);
        let second_quote = i < self.fe && self.rd(i + l1) == ch(b'\'');
        let starts_with_number = i < self.fe && is_digit(self.at(i) as u32);
        let can_be_lifetime = !second_quote && i < self.fe && (self.id_start_at(i) || starts_with_number);
        if !can_be_lifetime {
            return self.lex_char_lit(LIT_CHAR, i);
        }
        if self.at(i) == b'r' && self.rd(i + 1) == ch(b'#') && self.id_start_at(i + 2) {
            let e = self.eat_id_cont(i + 2 + self.clen(i + 2));
            return mk(LIFETIME, e, TF::RAW as u32, (i + 2) as u32);
        }
        let e = self.eat_id_cont(i + l1);
        // `'ab'` is a (too long) character literal; `'a#` is an unknown-prefix lifetime, lexed as a lifetime.
        if self.rd(e) == ch(b'\'') {
            return mk(LIT_CHAR, e + 1, 0, NO_SYM);
        }
        if starts_with_number {
            return mk_err(ec::BAD_LIFETIME, e);
        }
        mk(LIFETIME, e, 0, i as u32)
    }

    fn lex_nonascii(&self, p: usize) -> T {
        let (cp, l) = self.dec(p);
        let k = ucls(cp);
        if ws_cp(cp) {
            return self.lex_ws(p);
        }
        if k & 1 != 0 {
            return self.lex_ident(p, p, 0);
        }
        if k & 4 != 0 {
            return mk_err(ec::BAD_IDENT, self.eat_id_or_emoji(p + l));
        }
        mk_err(ec::UNKNOWN_CHAR, p + l)
    }

    /// The single-character token for ASCII byte `c` at `p`: a punct, a delimiter, or an unknown-character error.
    #[inline]
    pub fn lex_punct(c: u8, p: usize) -> T {
        let kind = match c {
            b'(' => OPEN_PAREN,
            b')' => OPEN_PAREN + 1,
            b'[' => OPEN_PAREN + 2,
            b']' => OPEN_PAREN + 3,
            b'{' => OPEN_PAREN + 4,
            b'}' => OPEN_PAREN + 5,
            b';' | b',' | b'.' | b'@' | b'#' | b'~' | b'?' | b':' | b'$' | b'=' | b'!' | b'<' | b'>' | b'-' | b'&'
            | b'|' | b'+' | b'*' | b'/' | b'^' | b'%' => PUNCT,
            _ => return mk_err(ec::UNKNOWN_CHAR, p + 1),
        };
        mk(kind, p + 1, 0, c as u32)
    }

    /// Lexes the token at `p` (< fe). Whitespace and plain comments come back as `K_SKIP`.
    pub fn lex_one(&self, p: usize) -> T {
        let c = self.at(p);
        if c >= 0x80 {
            return self.lex_nonascii(p);
        }
        if CLASS[c as usize] == super::cls::C_WS {
            return self.lex_ws(p);
        }
        let c1 = self.rd(p + 1);
        if c.is_ascii_digit() {
            return self.lex_number(p);
        }
        if c == b'/' {
            if c1 == ch(b'/') {
                return self.lex_line_comment(p);
            }
            if c1 == ch(b'*') {
                return self.lex_block_comment(p);
            }
            return mk(PUNCT, p + 1, 0, c as u32);
        }
        if c == b'"' {
            return self.str_tok(LIT_STR, self.scan_dq(p + 1));
        }
        if c == b'\'' {
            return self.lex_quote(p);
        }
        if c == b'r' {
            if c1 == ch(b'#') && self.id_start_at(p + 2) {
                let e = self.eat_id_cont(p + 2 + self.clen(p + 2));
                return mk(IDENT, e, TF::RAW as u32, (p + 2) as u32);
            }
            if c1 == ch(b'#') || c1 == ch(b'"') {
                return self.lex_raw_string(p + 1, LIT_RAW_STR);
            }
        } else if c == b'b' {
            if c1 == ch(b'\'') {
                return self.lex_char_lit(LIT_BYTE, p + 2);
            }
            if c1 == ch(b'"') {
                return self.str_tok(LIT_BYTE_STR, self.scan_dq(p + 2));
            }
            let c2 = self.rd(p + 2);
            if c1 == ch(b'r') && (c2 == ch(b'"') || c2 == ch(b'#')) {
                return self.lex_raw_string(p + 2, LIT_RAW_BYTE_STR);
            }
        } else if c == b'c' {
            if c1 == ch(b'"') {
                return self.str_tok(LIT_C_STR, self.scan_dq(p + 2));
            }
            let c2 = self.rd(p + 2);
            if c1 == ch(b'r') && (c2 == ch(b'"') || c2 == ch(b'#')) {
                return self.lex_raw_string(p + 2, LIT_RAW_C_STR);
            }
        }
        let cl = CLASS[c as usize];
        if cl == C_IDENT || cl == C_IDENT_RBC {
            return self.lex_ident(p, p, 0);
        }
        Self::lex_punct(c, p)
    }

    /// Where lexing of the file starting at `a` begins: after a UTF-8 BOM, and after a shebang line.
    pub fn file_prologue(&self, a: usize) -> usize {
        let mut p = a;
        if a + 3 <= self.fe && self.at(a) == 0xEF && self.at(a + 1) == 0xBB && self.at(a + 2) == 0xBF {
            p += 3;
        }
        if self.rd(p) == ch(b'#') && self.rd(p + 1) == ch(b'!') {
            // Not a shebang if the first token after `#!` (skipping whitespace and plain comments) is `[`.
            let mut i = p + 2;
            let mut bracket = false;
            while i < self.fe {
                let t = self.lex_one(i);
                if t.kind == K_SKIP {
                    i = t.end as usize;
                    continue;
                }
                bracket = t.kind == OPEN_PAREN + 2;
                break;
            }
            if !bracket {
                p += 2;
                while p < self.fe && self.at(p) != b'\n' {
                    p += 1;
                }
            }
        }
        p
    }
}
