//! A read-only view of one level's tokens, in the shape the cfg evaluator, attribute reader and module walker need.

use concorde_lex::{TokenFlags, TokenKind};

pub const NONE: u32 = u32::MAX;

/// Tokens of one lexed batch. Indices are batch-local; `lo`/`hi` are byte offsets into `src` (the whole global
/// source), and `tm` holds the matching delimiter's token index for every delimiter token.
#[derive(Clone, Copy)]
pub struct Toks<'a> {
    pub kind: &'a [u8],
    pub flags: &'a [u8],
    pub lo: &'a [u32],
    pub hi: &'a [u32],
    pub aux: &'a [u32],
    pub tm: &'a [u32],
    pub src: &'a [u8],
}

impl<'a> Toks<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        self.kind.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
    }

    #[inline]
    pub fn text(&self, i: usize) -> &'a [u8] {
        &self.src[self.lo[i] as usize..self.hi[i] as usize]
    }

    #[inline]
    pub fn is(&self, i: usize, k: TokenKind) -> bool {
        i < self.kind.len() && self.kind[i] == k as u8
    }

    /// A punctuation token with character `c`.
    #[inline]
    pub fn is_punct(&self, i: usize, c: u8) -> bool {
        self.is(i, TokenKind::Punct) && self.aux[i] == c as u32
    }

    #[inline]
    pub fn is_ident(&self, i: usize, name: &[u8]) -> bool {
        self.is(i, TokenKind::Ident) && self.text(i) == name
    }

    /// Whether token `i` opens a delimiter group.
    #[inline]
    pub fn is_open(&self, i: usize) -> bool {
        i < self.kind.len() && matches!(self.kind[i], 13 | 15 | 17)
    }

    /// Token index of the delimiter closing the group opened at `i` (which must be an opening delimiter).
    #[inline]
    pub fn close(&self, i: usize) -> usize {
        self.tm[i] as usize
    }

    /// Whether `i` is a joint-free `::` (two `:` puncts, the first joint).
    pub fn is_path_sep(&self, i: usize) -> bool {
        self.is_punct(i, b':') && self.flags[i] & TokenFlags::JOINT != 0 && self.is_punct(i + 1, b':')
    }

    /// The contents of a string literal token without quotes (`None` for other tokens, byte/raw strings with
    /// escapes are not decoded: module paths and cfg values in std are plain ASCII).
    /// The value of string literal `i` with its escapes resolved (`str_value` is the text between the quotes): a path
    /// `include!` names may be continued over lines (`"a.\<newline>   b"`).
    pub fn str_unescaped(&self, i: usize) -> Option<String> {
        let raw = self.str_value(i)?;
        let s = String::from_utf8_lossy(raw);
        if TokenKind::from_u8(*self.kind.get(i)?)? != TokenKind::LitStr || !s.contains('\\') {
            return Some(s.into_owned());
        }
        let mut out = String::new();
        let mut it = s.chars().peekable();
        while let Some(c) = it.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match it.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '0' => out.push('\0'),
                '\n' => {
                    while it.peek().is_some_and(|c| c.is_whitespace()) {
                        it.next();
                    }
                }
                'x' => {
                    let h: String = [it.next()?, it.next()?].iter().collect();
                    out.push(u8::from_str_radix(&h, 16).ok()? as char);
                }
                'u' => {
                    it.next()?;
                    let h: String = it.by_ref().take_while(|&c| c != '}').filter(|&c| c != '_').collect();
                    out.push(char::from_u32(u32::from_str_radix(&h, 16).ok()?)?);
                }
                c => out.push(c),
            }
        }
        Some(out)
    }

    pub fn str_value(&self, i: usize) -> Option<&'a [u8]> {
        let t = self.text(i);
        match TokenKind::from_u8(*self.kind.get(i)?)? {
            TokenKind::LitStr if t.len() >= 2 => Some(&t[1..t.len() - 1]),
            TokenKind::LitRawStr => {
                let hashes = t[1..].iter().take_while(|&&b| b == b'#').count();
                t.get(2 + hashes..t.len().checked_sub(1 + hashes)?)
            }
            _ => None,
        }
    }
}
