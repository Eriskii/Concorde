//! In-process pure-ASCII fast lexer for `TokenStream::from_str` (`method 9`) and `Literal::from_str` (`method 3`).
//!
//! Handles pure-ASCII identifiers (including raw `r#ident`), lifetimes, decimal/hex/octal/binary/suffixed integers,
//! simple decimal floats, double-quoted strings / byte strings / chars / bytes (both plain and standard ASCII escapes
//! `\n`, `\r`, `\t`, `\\`, `\0`, `\'`, `\"`, `\x00..\x7F`, plus `\x80..\xFF` in byte/byte-string literals), plain `//`
//! line comments, non-doc nested `/* ... */` block comments, balanced delimiters, exact spacing, and operator gluing.
//!
//! Returns `None` on any non-ASCII byte, doc comment (`///`, `//!`, `/**`, `/*!`), raw/C string, forbidden raw ident
//! (`r#self`, `r#super`, `r#crate`, `r#Self`, `r#_`), `\u{...}` or unknown escape, `\x80..\xFF` in `char`/`str`,
//! float scientific exponent, trailing-dot float, invalid base digit, unbalanced/mismatched delimiter, shebang, or
//! unknown byte so the caller falls back seamlessly to the compiler (`send_ask(0)` / `send_ask(1)`). Whenever `Some`
//! is returned, the resulting `Ts` / literal parts are identical to `concorde_expand`'s `Services::lex` /
//! `Services::literal` decoded through `stream::get_stream`.

use super::tokens::*;
use std::rc::Rc;

fn is_ws(c: u8) -> bool {
    c == b' ' || matches!(c, 9..=13)
}

fn is_ident_start(c: u8) -> bool {
    matches!(c, b'a'..=b'z' | b'A'..=b'Z' | b'_')
}

fn is_ident_cont(c: u8) -> bool {
    matches!(c, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_')
}

/// Whether `s` is a plain ASCII identifier (`[A-Za-z_][A-Za-z0-9_]*`), avoiding a pipe round-trip to the compiler.
pub fn is_ascii_ident(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || !is_ident_start(b[0]) {
        return false;
    }
    let mut i = 1;
    while i < b.len() {
        if !is_ident_cont(b[i]) {
            return false;
        }
        i += 1;
    }
    true
}

fn is_all_ascii(b: &[u8]) -> bool {
    let mut i = 0;
    while i < b.len() {
        if b[i] >= 0x80 {
            return false;
        }
        i += 1;
    }
    true
}

/// Printable ASCII byte valid inside an unescaped `'x'` or `b'x'` literal.
fn is_plain_char(c: u8) -> bool {
    matches!(c, 0x20..=0x7e) && c != b'\'' && c != b'\\'
}

fn is_punct(c: u8) -> bool {
    matches!(
        c,
        b';' | b',' | b'.' | b'@' | b'#' | b'~' | b'?' | b':' | b'$' | b'=' | b'!' | b'<' | b'>' | b'-' | b'&'
            | b'|' | b'+' | b'*' | b'/' | b'^' | b'%'
    )
}

/// Spacing of the token that just ended at byte index `i` (where `b` is pure ASCII).
fn next_spacing(b: &[u8], i: usize) -> u8 {
    let Some(&c) = b.get(i) else { return ALONE };
    if is_ws(c) || (c == b'/' && matches!(b.get(i + 1), Some(b'/' | b'*'))) {
        ALONE
    } else if is_punct(c) {
        JOINT
    } else {
        JOINT_HIDDEN
    }
}

fn scan_ident_suffix(b: &[u8], mut i: usize) -> usize {
    if i < b.len() && is_ident_start(b[i]) {
        i += 1;
        while i < b.len() && is_ident_cont(b[i]) {
            i += 1;
        }
    }
    i
}

/// Scans an unambiguous ASCII numeric literal starting at `start` (`is_digit(b[start])`).
/// Returns `(lit_kind, num_end, tok_end)` where `s[start..num_end]` is the number text and
/// `s[num_end..tok_end]` (when non-empty) is its ASCII identifier suffix.
fn scan_number(b: &[u8], start: usize) -> Option<(u8, usize, usize)> {
    let n = b.len();
    let mut i = start;
    let mut kind = lit::INTEGER;
    if b[i] == b'0' && i + 1 < n {
        let c1 = b[i + 1];
        if matches!(c1, b'x' | b'o' | b'b') {
            i += 2;
            let mut has_digit = false;
            while i < n {
                let c = b[i];
                let ok = match c1 {
                    b'x' => matches!(c, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F'),
                    b'b' => c == b'0' || c == b'1',
                    _ => matches!(c, b'0'..=b'7'),
                };
                if ok {
                    has_digit = true;
                    i += 1;
                } else if c == b'_' {
                    i += 1;
                } else {
                    break;
                }
            }
            if !has_digit || (i < n && b[i] == b'.') {
                return None;
            }
            if c1 != b'x' && i < n && matches!(b[i], b'0'..=b'9' | b'e' | b'E') {
                return None;
            }
            return Some((lit::INTEGER, i, scan_ident_suffix(b, i)));
        }
        if matches!(c1, b'X' | b'O' | b'B') {
            return None;
        }
    }
    i += 1;
    while i < n && (matches!(b[i], b'0'..=b'9') || b[i] == b'_') {
        i += 1;
    }
    if i < n && b[i] == b'.' {
        if i + 1 < n && matches!(b[i + 1], b'0'..=b'9') {
            kind = lit::FLOAT;
            i += 2;
            while i < n && (matches!(b[i], b'0'..=b'9') || b[i] == b'_') {
                i += 1;
            }
            if i < n && matches!(b[i], b'e' | b'E') {
                return None;
            }
            if i < n && b[i] == b'.' && !(i + 1 < n && (b[i + 1] == b'.' || is_ident_start(b[i + 1]))) {
                return None;
            }
        } else if i + 1 < n && (b[i + 1] == b'.' || is_ident_start(b[i + 1])) {
            return Some((lit::INTEGER, i, i));
        } else {
            return None;
        }
    } else if i < n && matches!(b[i], b'e' | b'E') {
        return None;
    }
    Some((kind, i, scan_ident_suffix(b, i)))
}

/// Advances past one ASCII escape sequence starting at `b[i] == b'\\'`, returning the next index or `None`.
fn scan_escape(b: &[u8], i: usize, is_byte: bool) -> Option<usize> {
    match *b.get(i + 1)? {
        b'n' | b'r' | b't' | b'\\' | b'0' | b'\'' | b'"' => Some(i + 2),
        b'x' => {
            let (&h0, &h1) = (b.get(i + 2)?, b.get(i + 3)?);
            let hex = |c| matches!(c, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F');
            if !hex(h0) || !hex(h1) || (!is_byte && !matches!(h0, b'0'..=b'7')) {
                return None;
            }
            Some(i + 4)
        }
        _ => None,
    }
}

/// Scans a double-quoted ASCII string (`is_byte == false`) or byte string (`is_byte == true`) starting at `open_quote`.
fn scan_quoted_str(b: &[u8], open_quote: usize, is_byte: bool) -> Option<usize> {
    let mut i = open_quote + 1;
    while i < b.len() && b[i] != b'"' {
        match b[i] {
            b'\r' => return None,
            b'\\' => i = scan_escape(b, i, is_byte)?,
            _ => i += 1,
        }
    }
    if i >= b.len() || (i + 1 < b.len() && is_ident_start(b[i + 1])) {
        return None;
    }
    Some(i)
}

/// Scans an ASCII `char` (`is_byte == false`) or `byte` (`is_byte == true`) literal starting at `open_quote`.
fn scan_char_lit(b: &[u8], open_quote: usize, is_byte: bool) -> Option<usize> {
    let i = open_quote + 1;
    let c = *b.get(i)?;
    let close = if c == b'\\' {
        scan_escape(b, i, is_byte)?
    } else if is_plain_char(c) {
        i + 1
    } else {
        return None;
    };
    if b.get(close) != Some(&b'\'') || (close + 1 < b.len() && is_ident_start(b[close + 1])) {
        return None;
    }
    Some(close)
}

/// Fast pure-ASCII `Literal::from_str` (`method 3`): returns `(kind, hashes, sym, suffix)` without pipe IPC.
pub fn lex_literal(s: &str) -> Option<(u8, u8, &str, Option<&str>)> {
    let raw = s.as_bytes();
    if !is_all_ascii(raw) {
        return None;
    }
    let (mut lo, mut hi) = (0, raw.len());
    while lo < hi && is_ws(raw[lo]) {
        lo += 1;
    }
    while hi > lo && is_ws(raw[hi - 1]) {
        hi -= 1;
    }
    if lo >= hi {
        return None;
    }
    let t = &s[lo..hi];
    let b = t.as_bytes();
    let n = b.len();
    match b[0] {
        b'-' | b'0'..=b'9' => {
            let num_start = (b[0] == b'-') as usize;
            if num_start >= n || !matches!(b[num_start], b'0'..=b'9') {
                return None;
            }
            let (kind, num_end, tok_end) = scan_number(b, num_start)?;
            (tok_end == n).then(|| (kind, 0, &t[..num_end], (tok_end > num_end).then(|| &t[num_end..tok_end])))
        }
        b'"' => (scan_quoted_str(b, 0, false)? + 1 == n).then(|| (lit::STR, 0, &t[1..n - 1], None)),
        b'\'' => (scan_char_lit(b, 0, false)? + 1 == n).then(|| (lit::CHAR, 0, &t[1..n - 1], None)),
        b'b' if n >= 3 && b[1] == b'"' => {
            (scan_quoted_str(b, 1, true)? + 1 == n).then(|| (lit::BYTE_STR, 0, &t[2..n - 1], None))
        }
        b'b' if n >= 3 && b[1] == b'\'' => {
            (scan_char_lit(b, 1, true)? + 1 == n).then(|| (lit::BYTE, 0, &t[2..n - 1], None))
        }
        _ => None,
    }
}

/// Fast pure-ASCII `TokenStream::from_str` (`method 9`): builds a `Ts` in-process without pipe IPC.
pub fn lex_stream(s: &str, span: Sp) -> Option<Ts> {
    let b = s.as_bytes();
    let n = b.len();
    if !is_all_ascii(b) || (n >= 2 && b[0] == b'#' && b[1] == b'!' && (n < 3 || b[2] != b'[')) {
        return None;
    }
    let mut i = 0;
    while i < n && is_ws(b[i]) {
        i += 1;
    }
    if i == n {
        return Some(empty());
    }
    let mut stack: Vec<(u8, u8, Ts)> = Vec::new();
    let mut cur: Ts = alloc_ts((n / 4).max(4));
    while i < n {
        let c = b[i];
        if is_ws(c) {
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < n {
            match b[i + 1] {
                b'/' => {
                    if matches!(b.get(i + 2), Some(b'/' | b'!')) {
                        return None;
                    }
                    i += 2;
                    while i < n && b[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                b'*' => {
                    if matches!(b.get(i + 2), None | Some(b'*' | b'!')) {
                        return None;
                    }
                    let mut depth: u32 = 1;
                    i += 2;
                    while depth > 0 {
                        if i + 1 >= n {
                            return None;
                        }
                        if b[i] == b'/' && b[i + 1] == b'*' {
                            depth += 1;
                            i += 2;
                        } else if b[i] == b'*' && b[i + 1] == b'/' {
                            depth -= 1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    continue;
                }
                _ => {}
            }
        }
        if let Some(delim) = match c { b'(' => Some(PAREN), b'[' => Some(BRACKET), b'{' => Some(BRACE), _ => None } {
            i += 1;
            stack.push((delim, next_spacing(b, i), std::mem::replace(&mut cur, alloc_ts(8))));
            continue;
        }
        if let Some(want) = match c { b')' => Some(PAREN), b']' => Some(BRACKET), b'}' => Some(BRACE), _ => None } {
            let (delim, open_spacing, outer) = stack.pop().filter(|f| f.0 == want)?;
            i += 1;
            let stream = std::mem::replace(&mut cur, outer);
            push_tree(
                Rc::get_mut(&mut cur).unwrap(),
                Tree::Group { delim, open: span, close: span, open_spacing, close_spacing: next_spacing(b, i), stream },
            );
            continue;
        }
        let tok = if is_ident_start(c) {
            let lo = i;
            i = scan_ident_suffix(b, lo);
            let word = &s[lo..i];
            match (word, b.get(i)) {
                ("b", Some(b'"')) => {
                    let close = scan_quoted_str(b, i, true)?;
                    let sym = Txt::new(&s[i + 1..close]);
                    i = close + 1;
                    Tok::Lit { kind: lit::BYTE_STR, hashes: 0, sym, suffix: None }
                }
                ("b", Some(b'\'')) => {
                    let close = scan_char_lit(b, i, true)?;
                    let sym = Txt::new(&s[i + 1..close]);
                    i = close + 1;
                    Tok::Lit { kind: lit::BYTE, hashes: 0, sym, suffix: None }
                }
                ("r", Some(b'#')) if b.get(i + 1).is_some_and(|&c| is_ident_start(c)) => {
                    let end = scan_ident_suffix(b, i + 1);
                    let raw_name = &s[i + 1..end];
                    if matches!(raw_name, "self" | "super" | "crate" | "Self" | "_") {
                        return None;
                    }
                    i = end;
                    Tok::Ident { sym: Txt::new(raw_name), raw: true }
                }
                ("r" | "b" | "c" | "br" | "cr" | "k", Some(b'"' | b'\'' | b'#')) => return None,
                _ => Tok::Ident { sym: Txt::new(word), raw: false },
            }
        } else if matches!(c, b'0'..=b'9') {
            let (kind, num_end, tok_end) = scan_number(b, i)?;
            let sym = Txt::new(&s[i..num_end]);
            let suffix = (tok_end > num_end).then(|| Txt::new(&s[num_end..tok_end]));
            i = tok_end;
            Tok::Lit { kind, hashes: 0, sym, suffix }
        } else if c == b'"' {
            let close = scan_quoted_str(b, i, false)?;
            let sym = Txt::new(&s[i + 1..close]);
            i = close + 1;
            Tok::Lit { kind: lit::STR, hashes: 0, sym, suffix: None }
        } else if c == b'\'' {
            if let Some(close) = scan_char_lit(b, i, false) {
                let sym = Txt::new(&s[i + 1..close]);
                i = close + 1;
                Tok::Lit { kind: lit::CHAR, hashes: 0, sym, suffix: None }
            } else if b.get(i + 1).is_some_and(|&c| is_ident_start(c)) {
                let name_lo = i + 1;
                i = scan_ident_suffix(b, name_lo);
                let name = &s[name_lo..i];
                if (name == "r" && b.get(i) == Some(&b'#')) || b.get(i) == Some(&b'\'') {
                    return None;
                }
                Tok::Lifetime { name: Txt::new(name), raw: false }
            } else {
                return None;
            }
        } else if is_punct(c) {
            if c == b'#' && matches!(b.get(i + 1), Some(b'"' | b'#')) {
                return None;
            }
            i += 1;
            Tok::Op(Op::ch(c))
        } else {
            return None;
        };
        push_tree(Rc::get_mut(&mut cur).unwrap(), Tree::Token(tok, next_spacing(b, i), span));
    }
    stack.is_empty().then_some(cur)
}
