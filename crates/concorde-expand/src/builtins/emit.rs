//! Helpers for builtins that synthesize tokens.

use super::Call;
use crate::driver::Expander;
use crate::tok::*;

pub struct Emit<'a> {
    pub ex: &'a mut Expander,
    /// Context of the tokens the builtin introduces (its expansion's mark), and the span they borrow.
    pub ctx: u32,
    pub span: (u32, u32),
    pub call_ctx: u32,
}

impl<'a> Emit<'a> {
    pub fn new(ex: &'a mut Expander, call: &Call, macro_id: u32) -> Emit<'a> {
        let t = call.path_tok as usize;
        let call_ctx = ex.toks.ctx[t];
        let (_, base) = ex.hyg.begin(macro_id, crate::hygiene::TRANSP_SEMI, &[0], call.path_tok, call_ctx);
        let span = (ex.toks.lo[t], ex.toks.hi[t]);
        Emit { ex, ctx: base, span, call_ctx }
    }

    pub fn raw(&mut self, kind_: u8, flags: u8, lo: u32, hi: u32, aux: u32, ctx: u32) {
        self.ex.toks.push(kind_, flags, lo, hi, aux, ctx);
    }
    pub fn ident(&mut self, name: &str) {
        let s = self.ex.syms.intern(&mut self.ex.src, name.as_bytes());
        self.raw(kind::IDENT, 0, self.span.0, self.span.1, s, self.ctx);
    }
    /// An identifier in the call site's context (what the user wrote).
    pub fn user_ident(&mut self, sym: u32) {
        self.raw(kind::IDENT, 0, self.span.0, self.span.1, sym, self.call_ctx);
    }
    pub fn dollar_crate(&mut self) {
        self.raw(kind::IDENT, 0, self.span.0, self.span.1, DOLLAR_CRATE, self.ctx);
    }
    pub fn punct(&mut self, c: char, joint: bool) {
        self.raw(kind::PUNCT, if joint { F_JOINT } else { 0 }, self.span.0, self.span.1, c as u32, 0);
    }
    pub fn open(&mut self, c: char) {
        let k = match c {
            '(' => kind::OPEN_PAREN,
            '[' => kind::OPEN_BRACKET,
            _ => kind::OPEN_BRACE,
        };
        self.raw(k, 0, self.span.0, self.span.1, c as u32, 0);
    }
    pub fn close(&mut self, c: char) {
        let k = match c {
            ')' => kind::CLOSE_PAREN,
            ']' => kind::CLOSE_BRACKET,
            _ => kind::CLOSE_BRACE,
        };
        self.raw(k, 0, self.span.0, self.span.1, c as u32, 0);
    }
    /// `::` between path segments.
    pub fn colons(&mut self) {
        self.punct(':', true);
        self.punct(':', false);
    }
    /// `$crate::a::b` (the macro's own crate).
    pub fn crate_path(&mut self, segs: &[&str]) {
        self.dollar_crate();
        for s in segs {
            self.colons();
            self.ident(s);
        }
    }
    pub fn str_lit(&mut self, value: &str) {
        let mut text = String::from("\"");
        for ch in value.chars() {
            match ch {
                '"' => text.push_str("\\\""),
                '\\' => text.push_str("\\\\"),
                '\n' => text.push_str("\\n"),
                '\r' => text.push_str("\\r"),
                '\t' => text.push_str("\\t"),
                '\0' => text.push_str("\\0"),
                c => text.push(c),
            }
        }
        text.push('"');
        let (lo, hi) = self.ex.src.add(text.as_bytes());
        self.raw(kind::LIT_STR, 0, lo, hi, NO_SYM, 0);
    }
    pub fn byte_str_lit(&mut self, bytes: &[u8]) {
        let mut text = String::from("b\"");
        for &b in bytes {
            match b {
                b'"' => text.push_str("\\\""),
                b'\\' => text.push_str("\\\\"),
                0x20..=0x7e => text.push(b as char),
                _ => text.push_str(&format!("\\x{b:02x}")),
            }
        }
        text.push('"');
        let (lo, hi) = self.ex.src.add(text.as_bytes());
        self.raw(kind::LIT_BYTE_STR, 0, lo, hi, NO_SYM, 0);
    }
    pub fn int_lit(&mut self, n: u64) {
        let (lo, hi) = self.ex.src.add(n.to_string().as_bytes());
        self.raw(kind::LIT_INT, 0, lo, hi, NO_SYM, 0);
    }
    /// Copies tokens `lo..hi` unchanged (contexts included).
    pub fn copy(&mut self, lo: usize, hi: usize) {
        for i in lo..hi {
            self.ex.toks.copy_from(i, self.ex.toks.ctx[i]);
        }
    }
}

/// Splits `lo..hi` at depth-0 commas.
pub fn split_commas(t: &Toks, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut v = vec![];
    let mut start = lo;
    let mut i = lo;
    while i < hi {
        if kind::is_open(t.kind[i]) {
            i = group_end(&t.view(), i, hi) + 1;
            continue;
        }
        if t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32 {
            v.push((start, i));
            start = i + 1;
        }
        i += 1;
    }
    if start < hi {
        v.push((start, hi));
    }
    v
}

/// Splits `lo..hi` into comma-separated expressions, as rustc's parser does for `assert!` and `format_args!`: a part
/// ends where the expression starting there ends (`frag::expr::skip_expr`), so the comma of `f::<A, B>()` stays
/// inside it. A part that is no expression, or does not end at a comma, ends at the next depth-0 comma instead.
pub fn split_exprs(t: &Toks, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let rec = crate::frag::Rec { v: t.view(), end: hi };
    let comma = |i: usize| t.kind[i] == kind::PUNCT && t.aux[i] == b',' as u32;
    let mut v = vec![];
    let mut i = lo;
    while i < hi {
        let e = crate::frag::expr::skip_expr(&rec, i) as usize;
        let end = if e != NONE as usize && e > i && (e == hi || comma(e)) {
            e
        } else {
            split_commas(t, i, hi).first().map_or(hi, |p| p.1)
        };
        v.push((i, end));
        i = end + 1;
    }
    v
}

/// Value of a string literal token (escapes resolved, raw strings unwrapped).
pub fn unquote(text: &[u8], kind_: u8) -> Option<String> {
    let s = std::str::from_utf8(text).ok()?;
    let s = s.trim_start_matches(['b', 'c']);
    if kind_ == kind::LIT_RAW_STR || kind_ == kind::LIT_RAW_BYTE_STR || kind_ == kind::LIT_RAW_C_STR {
        let s = s.trim_start_matches('r');
        let n = s.chars().take_while(|&c| c == '#').count();
        return Some(s[n + 1..s.len() - n - 1].to_string());
    }
    let inner = &s[1..s.len() - 1];
    let mut out = String::new();
    let mut it = inner.chars().peekable();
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
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'x' => {
                let h: String = [it.next()?, it.next()?].iter().collect();
                out.push(u8::from_str_radix(&h, 16).ok()? as char);
            }
            'u' => {
                it.next()?;
                let mut h = String::new();
                for c in it.by_ref() {
                    if c == '}' {
                        break;
                    }
                    h.push(c);
                }
                out.push(char::from_u32(u32::from_str_radix(&h.replace('_', ""), 16).ok()?)?);
            }
            '\n' => {
                while it.peek().is_some_and(|c| c.is_whitespace()) {
                    it.next();
                }
            }
            _ => return None,
        }
    }
    Some(out)
}
