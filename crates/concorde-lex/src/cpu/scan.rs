//! Scanners for strings, block comments, raw strings and character literals: ports of `shaders/lex_scan.metal`
//! for a file lexed in one piece (the chunk end is the file end, so a scan never crosses; it either closes or runs
//! to the end of the file).

use super::cls::Src;
use super::simd::{find1, find2};

/// Result of a scan. `done`: the construct closed and `pos` is just past its closing delimiter. Otherwise it ran
/// unterminated and `pos` is where the token ends. `cnt` is the raw string's hash count.
#[derive(Clone, Copy)]
pub struct Scan {
    pub done: bool,
    pub pos: usize,
    pub cnt: u32,
}

#[inline(always)]
fn done(pos: usize, cnt: u32) -> Scan {
    Scan { done: true, pos, cnt }
}

#[inline(always)]
fn unterm(pos: usize, cnt: u32) -> Scan {
    Scan { done: false, pos, cnt }
}

impl Src<'_> {
    /// Body of a double-quoted string from `i`. A backslash only protects a following backslash or quote.
    pub fn scan_dq(&self, mut i: usize) -> Scan {
        loop {
            i = find2(self.b, i, self.fe, b'"', b'\\');
            if i >= self.fe {
                return unterm(self.fe, 0);
            }
            let c = self.at(i);
            i += 1;
            if c == b'"' {
                return done(i, 0);
            }
            let n = self.rd(i);
            if n == b'\\' as u32 || n == b'"' as u32 {
                i += 1;
            }
        }
    }

    /// Block comment body from `i` at nesting depth `depth` (at least 1).
    pub fn scan_block(&self, mut i: usize, mut depth: u32) -> Scan {
        loop {
            i = find2(self.b, i, self.fe, b'/', b'*');
            if i >= self.fe {
                return unterm(self.fe, depth);
            }
            let c = self.at(i);
            i += 1;
            if c == b'/' && self.rd(i) == b'*' as u32 {
                i += 1;
                depth += 1;
            } else if c == b'*' && self.rd(i) == b'/' as u32 {
                i += 1;
                depth -= 1;
                if depth == 0 {
                    return done(i, 0);
                }
            }
        }
    }

    /// Raw string body from `i`, terminated by a quote and `n` hashes. Extra hashes after the terminator stay out.
    pub fn scan_raw(&self, mut i: usize, n: u32) -> Scan {
        loop {
            i = find1(self.b, i, self.fe, b'"');
            if i >= self.fe {
                return unterm(self.fe, n);
            }
            i += 1;
            let mut h = 0;
            while h < n && self.rd(i) == b'#' as u32 {
                h += 1;
                i += 1;
            }
            if h == n {
                return done(i, n);
            }
        }
    }

    /// The multi-character loop of `rustc_lexer`'s `single_quoted_string`, with `i` at the next character.
    fn scan_char_loop(&self, mut i: usize) -> Scan {
        loop {
            if i >= self.fe {
                return unterm(self.fe, 0);
            }
            let c = self.at(i);
            if c == b'\'' {
                return done(i + 1, 0);
            }
            if c == b'/' || (c == b'\n' && self.rd(i + 1) != b'\'' as u32) {
                return unterm(i, 0);
            }
            i += if c == b'\\' { 2 } else { 1 };
        }
    }

    /// `rustc_lexer`'s `single_quoted_string`, with `i` at the first character after the opening quote.
    pub fn scan_char(&self, i: usize) -> Scan {
        if i < self.fe {
            let l = self.clen(i);
            if self.at(i) != b'\\' && self.rd(i + l) == b'\'' as u32 {
                return done(i + l + 1, 0);
            }
        }
        self.scan_char_loop(i)
    }
}
