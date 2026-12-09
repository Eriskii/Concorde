//! Byte access, UTF-8 decoding and character classes: a port of `shaders/lex_util.metal`, with the same quirks
//! (malformed UTF-8 decodes as U+FFFD of length 1, no overlong or surrogate checks), because the CPU lexer must
//! agree with the GPU lexer on every input, valid UTF-8 or not.

use crate::unicode::CLASS_TABLE;

/// Offset of the 64-byte blocks in `CLASS_TABLE` (after the `u16` block index).
const UT_BLOCKS: usize = (0x110000 >> 6) * 2;

/// One file's bytes: `b` is the whole source buffer, `fe` the end of this file in it. Reads at and after `fe`
/// yield 0 through [`Src::rd`], like `rustc_lexer`'s EOF character.
#[derive(Clone, Copy)]
pub struct Src<'a> {
    pub b: &'a [u8],
    pub fe: usize,
}

impl Src<'_> {
    /// Byte at `i`, which must be below `fe`.
    #[inline(always)]
    pub fn at(&self, i: usize) -> u8 {
        debug_assert!(i < self.fe && self.fe <= self.b.len());
        unsafe { *self.b.get_unchecked(i) }
    }

    /// Byte at `i`, or 0 at and after the end of the file.
    #[inline(always)]
    pub fn rd(&self, i: usize) -> u32 {
        if i < self.fe { self.at(i) as u32 } else { 0 }
    }

    /// Code point and byte length of the character at `i` (`i < fe`).
    #[inline]
    pub fn dec(&self, i: usize) -> (u32, usize) {
        let b0 = self.at(i) as u32;
        if b0 < 0x80 {
            return (b0, 1);
        }
        let n = if b0 >= 0xF0 {
            3
        } else if b0 >= 0xE0 {
            2
        } else {
            1
        };
        if !(0xC2..=0xF4).contains(&b0) || i + n >= self.fe {
            return (0xFFFD, 1);
        }
        let mut cp = match n {
            1 => b0 & 0x1F,
            2 => b0 & 0x0F,
            _ => b0 & 0x07,
        };
        for k in 1..=n {
            let c = self.at(i + k) as u32;
            if c & 0xC0 != 0x80 {
                return (0xFFFD, 1);
            }
            cp = (cp << 6) | (c & 0x3F);
        }
        if cp > 0x10FFFF {
            return (0xFFFD, 1);
        }
        (cp, n + 1)
    }

    /// Length in bytes of the character at `i`; 0 at EOF.
    #[inline]
    pub fn clen(&self, i: usize) -> usize {
        if i >= self.fe {
            0
        } else if self.at(i) < 0x80 {
            1
        } else {
            self.dec(i).1
        }
    }

    #[inline]
    pub fn id_start_at(&self, i: usize) -> bool {
        if i >= self.fe {
            return false;
        }
        let c = self.at(i);
        if c < 0x80 { is_id_start_ascii(c) } else { ucls(self.dec(i).0) & 1 != 0 }
    }

    #[inline]
    pub fn emoji_at(&self, i: usize) -> bool {
        i < self.fe && self.at(i) >= 0x80 && ucls(self.dec(i).0) & 4 != 0
    }

    /// Skips id_continue characters from `i`.
    pub fn eat_id_cont(&self, mut i: usize) -> usize {
        loop {
            i = crate::cpu::simd::skip_ident(self.b, i, self.fe);
            if i >= self.fe || self.at(i) < 0x80 {
                return i;
            }
            let (cp, l) = self.dec(i);
            if ucls(cp) & 2 == 0 {
                return i;
            }
            i += l;
        }
    }

    /// `rustc_lexer`'s `eat_identifier`: an id_start character and then id_continue characters, or nothing.
    pub fn eat_identifier(&self, i: usize) -> usize {
        if !self.id_start_at(i) {
            return i;
        }
        self.eat_id_cont(i + self.clen(i))
    }

    /// Skips id_continue, emoji or zero-width-joiner characters from `i` (`rustc_lexer`'s `invalid_ident`).
    pub fn eat_id_or_emoji(&self, mut i: usize) -> usize {
        while i < self.fe {
            let c = self.at(i);
            if c < 0x80 {
                if !is_id_cont_ascii(c) {
                    break;
                }
                i += 1;
            } else {
                let (cp, l) = self.dec(i);
                if cp != 0x200D && ucls(cp) & 6 == 0 {
                    break;
                }
                i += l;
            }
        }
        i
    }

    /// Whether a token starting at `i` is a single-character punct (the JOINT flag of the punct before it).
    #[inline]
    pub fn punct_start(&self, i: usize) -> bool {
        if i >= self.fe {
            return false;
        }
        let c = self.at(i);
        if c == b'/' {
            let n = self.rd(i + 1);
            return n != b'/' as u32 && n != b'*' as u32;
        }
        CLASS[c as usize] == C_PUNCT
    }
}

/// Unicode class of a code point: bit 0 XID_Start, bit 1 XID_Continue, bit 2 emoji.
#[inline]
pub fn ucls(cp: u32) -> u32 {
    let hi = (cp >> 6) as usize;
    let idx = CLASS_TABLE[hi * 2] as usize | (CLASS_TABLE[hi * 2 + 1] as usize) << 8;
    CLASS_TABLE[UT_BLOCKS + idx * 64 + (cp & 63) as usize] as u32
}

#[inline(always)]
pub fn is_id_start_ascii(c: u8) -> bool {
    CLASS[c as usize] == C_IDENT || CLASS[c as usize] == C_IDENT_RBC
}

#[inline(always)]
pub fn is_id_cont_ascii(c: u8) -> bool {
    is_id_start_ascii(c) || c.is_ascii_digit()
}

#[inline(always)]
pub fn is_digit(c: u32) -> bool {
    c.wrapping_sub(48) < 10
}

/// Unicode whitespace (beyond ASCII) that `rustc_lexer` skips.
#[inline]
pub fn ws_cp(cp: u32) -> bool {
    matches!(cp, 0x85 | 0x200E | 0x200F | 0x2028 | 0x2029)
}

// Byte classes for the dispatch of the main loop.
pub const C_OTHER: u8 = 0; // controls, backtick, backslash, DEL: an unknown-character error
pub const C_WS: u8 = 1;
pub const C_IDENT: u8 = 2; // letter or `_` other than r, b, c
pub const C_IDENT_RBC: u8 = 3; // r, b or c: may start a raw/byte/c string or raw identifier
pub const C_DIGIT: u8 = 4;
pub const C_PUNCT: u8 = 5; // single-character punct except `/`
pub const C_DELIM: u8 = 6; // ( ) [ ] { }
pub const C_SLASH: u8 = 7;
pub const C_DQUOTE: u8 = 8;
pub const C_SQUOTE: u8 = 9;
pub const C_NONASCII: u8 = 10;

pub static CLASS: [u8; 256] = build_class();

const fn build_class() -> [u8; 256] {
    let mut t = [C_OTHER; 256];
    let mut c = 0;
    while c < 256 {
        let b = c as u8;
        t[c] = match b {
            b' ' | 9..=13 => C_WS,
            b'r' | b'b' | b'c' => C_IDENT_RBC,
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => C_IDENT,
            b'0'..=b'9' => C_DIGIT,
            b';' | b',' | b'.' | b'@' | b'#' | b'~' | b'?' | b':' | b'$' | b'=' | b'!' | b'<' | b'>' | b'-' | b'&'
            | b'|' | b'+' | b'*' | b'^' | b'%' => C_PUNCT,
            b'(' | b')' | b'[' | b']' | b'{' | b'}' => C_DELIM,
            b'/' => C_SLASH,
            b'"' => C_DQUOTE,
            b'\'' => C_SQUOTE,
            0x80..=0xFF => C_NONASCII,
            _ => C_OTHER,
        };
        c += 1;
    }
    t
}
