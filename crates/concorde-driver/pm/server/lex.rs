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

fn is_ws(c: u8) -> bool {
    c == b' ' || (c >= 9 && c <= 13)
}

fn is_ident_start(c: u8) -> bool {
    (c >= b'a' && c <= b'z') || (c >= b'A' && c <= b'Z') || c == b'_'
}

fn is_ident_cont(c: u8) -> bool {
    is_ident_start(c) || (c >= b'0' && c <= b'9')
}

fn is_digit(c: u8) -> bool {
    c >= b'0' && c <= b'9'
}

fn is_hex_digit(c: u8) -> bool {
    is_digit(c) || (c >= b'a' && c <= b'f') || (c >= b'A' && c <= b'F')
}

/// Printable ASCII byte valid inside an unescaped `'x'` or `b'x'` literal.
fn is_plain_char(c: u8) -> bool {
    c >= 0x20 && c < 0x7f && c != b'\'' && c != b'\\'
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
    if i >= b.len() {
        return ALONE;
    }
    let c = b[i];
    if is_ws(c) {
        return ALONE;
    }
    if c == b'/' && i + 1 < b.len() && (b[i + 1] == b'/' || b[i + 1] == b'*') {
        return ALONE;
    }
    if is_punct(c) {
        JOINT
    } else {
        JOINT_HIDDEN
    }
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
        if c1 == b'x' {
            i += 2;
            let mut has_digit = false;
            while i < n {
                let c = b[i];
                if is_hex_digit(c) {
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
            let num_end = i;
            if i < n && is_ident_start(b[i]) {
                i += 1;
                while i < n && is_ident_cont(b[i]) {
                    i += 1;
                }
            }
            return Some((lit::INTEGER, num_end, i));
        }
        if c1 == b'o' || c1 == b'b' {
            let max_digit = if c1 == b'b' { b'1' } else { b'7' };
            i += 2;
            let mut has_digit = false;
            while i < n {
                let c = b[i];
                if c >= b'0' && c <= max_digit {
                    has_digit = true;
                    i += 1;
                } else if c == b'_' {
                    i += 1;
                } else {
                    break;
                }
            }
            if !has_digit {
                return None;
            }
            if i < n && (is_digit(b[i]) || b[i] == b'.' || b[i] == b'e' || b[i] == b'E') {
                return None;
            }
            let num_end = i;
            if i < n && is_ident_start(b[i]) {
                i += 1;
                while i < n && is_ident_cont(b[i]) {
                    i += 1;
                }
            }
            return Some((lit::INTEGER, num_end, i));
        }
        if c1 == b'X' || c1 == b'O' || c1 == b'B' {
            return None;
        }
    }
    i += 1;
    while i < n && (is_digit(b[i]) || b[i] == b'_') {
        i += 1;
    }
    if i < n && b[i] == b'.' {
        if i + 1 < n && is_digit(b[i + 1]) {
            kind = lit::FLOAT;
            i += 2;
            while i < n && (is_digit(b[i]) || b[i] == b'_') {
                i += 1;
            }
            if i < n && (b[i] == b'e' || b[i] == b'E') {
                return None;
            }
            if i < n && b[i] == b'.' && !(i + 1 < n && (b[i + 1] == b'.' || is_ident_start(b[i + 1]))) {
                return None;
            }
        } else if i + 1 < n && (b[i + 1] == b'.' || is_ident_start(b[i + 1])) {
            // Range (`0..1`, `0..=1`) or field/method (`0.foo`): `.` starts the next token.
            return Some((lit::INTEGER, i, i));
        } else {
            return None;
        }
    } else if i < n && (b[i] == b'e' || b[i] == b'E') {
        return None;
    }
    let num_end = i;
    if i < n && is_ident_start(b[i]) {
        i += 1;
        while i < n && is_ident_cont(b[i]) {
            i += 1;
        }
    }
    Some((kind, num_end, i))
}

/// Scans a double-quoted ASCII string (`is_byte == false`) or byte string (`is_byte == true`) starting at its opening
/// `"` (`open_quote`). Handles plain ASCII plus standard escapes (`\n`, `\r`, `\t`, `\\`, `\0`, `\'`, `\"`,
/// `\x00..\x7F`, and `\x80..\xFF` when `is_byte`). Returns the index of the closing `"`, or `None` on `\r`, `\u{...}`,
/// invalid/unknown escapes, unterminated strings, or suffixes.
fn scan_quoted_str(b: &[u8], open_quote: usize, is_byte: bool) -> Option<usize> {
    let n = b.len();
    let mut i = open_quote + 1;
    while i < n && b[i] != b'"' {
        let c = b[i];
        if c == b'\r' {
            return None;
        }
        if c == b'\\' {
            if i + 1 >= n {
                return None;
            }
            match b[i + 1] {
                b'n' | b'r' | b't' | b'\\' | b'0' | b'\'' | b'"' => {
                    i += 2;
                    continue;
                }
                b'x' => {
                    if i + 3 >= n || !is_hex_digit(b[i + 2]) || !is_hex_digit(b[i + 3]) {
                        return None;
                    }
                    if !is_byte && !(b[i + 2] >= b'0' && b[i + 2] <= b'7') {
                        return None;
                    }
                    i += 4;
                    continue;
                }
                _ => return None,
            }
        }
        i += 1;
    }
    if i >= n {
        return None;
    }
    let after = i + 1;
    if after < n && is_ident_start(b[after]) {
        return None;
    }
    Some(i)
}

/// Scans an ASCII `char` (`is_byte == false`) or `byte` (`is_byte == true`) literal starting at its opening `'`
/// (`open_quote`). Handles printable unescaped ASCII plus standard escapes (`\n`, `\r`, `\t`, `\\`, `\0`, `\'`, `\"`,
/// `\x00..\x7F`, and `\x80..\xFF` when `is_byte`). Returns the index of the closing `'`, or `None` on anything else.
fn scan_char_lit(b: &[u8], open_quote: usize, is_byte: bool) -> Option<usize> {
    let n = b.len();
    let i = open_quote + 1;
    if i >= n {
        return None;
    }
    let close = if b[i] == b'\\' {
        if i + 1 >= n {
            return None;
        }
        match b[i + 1] {
            b'n' | b'r' | b't' | b'\\' | b'0' | b'\'' | b'"' => {
                if i + 2 >= n || b[i + 2] != b'\'' {
                    return None;
                }
                i + 2
            }
            b'x' => {
                if i + 4 >= n || !is_hex_digit(b[i + 2]) || !is_hex_digit(b[i + 3]) || b[i + 4] != b'\'' {
                    return None;
                }
                if !is_byte && !(b[i + 2] >= b'0' && b[i + 2] <= b'7') {
                    return None;
                }
                i + 4
            }
            _ => return None,
        }
    } else if i + 1 < n && b[i + 1] == b'\'' && is_plain_char(b[i]) {
        i + 1
    } else {
        return None;
    };
    let after = close + 1;
    if after < n && is_ident_start(b[after]) {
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
    let mut lo = 0;
    let mut hi = raw.len();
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
    let c0 = b[0];
    if c0 == b'-' || is_digit(c0) {
        let num_start = if c0 == b'-' { 1 } else { 0 };
        if num_start >= n || !is_digit(b[num_start]) {
            return None;
        }
        let (kind, num_end, tok_end) = scan_number(b, num_start)?;
        if tok_end != n {
            return None;
        }
        let suffix = if tok_end > num_end { Some(&t[num_end..tok_end]) } else { None };
        return Some((kind, 0, &t[..num_end], suffix));
    }
    if c0 == b'"' {
        let close = scan_quoted_str(b, 0, false)?;
        if close + 1 != n {
            return None;
        }
        return Some((lit::STR, 0, &t[1..close], None));
    }
    if c0 == b'\'' {
        let close = scan_char_lit(b, 0, false)?;
        if close + 1 != n {
            return None;
        }
        return Some((lit::CHAR, 0, &t[1..close], None));
    }
    if c0 == b'b' && n >= 3 {
        if b[1] == b'"' {
            let close = scan_quoted_str(b, 1, true)?;
            if close + 1 != n {
                return None;
            }
            return Some((lit::BYTE_STR, 0, &t[2..close], None));
        }
        if b[1] == b'\'' {
            let close = scan_char_lit(b, 1, true)?;
            if close + 1 != n {
                return None;
            }
            return Some((lit::BYTE, 0, &t[2..close], None));
        }
    }
    None
}

/// Fast pure-ASCII `TokenStream::from_str` (`method 9`): builds a `Ts` in-process without pipe IPC.
pub fn lex_stream(s: &str, span: Sp) -> Option<Ts> {
    let b = s.as_bytes();
    let n = b.len();
    if !is_all_ascii(b) {
        return None;
    }
    // Preserve compiler shebang handling when the input begins with `#!` not immediately followed by `[`.
    if n >= 2 && b[0] == b'#' && b[1] == b'!' && (n < 3 || b[2] != b'[') {
        return None;
    }
    let mut i = 0;
    while i < n && is_ws(b[i]) {
        i += 1;
    }
    if i == n {
        return Some(empty());
    }
    let mut stack: Vec<(u8, u8, Vec<Tree>)> = Vec::new();
    let mut cur: Vec<Tree> = Vec::with_capacity((n / 4).max(4));
    while i < n {
        let c = b[i];
        if is_ws(c) {
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < n {
            let c1 = b[i + 1];
            if c1 == b'/' {
                // Fall back on outer/inner doc comments (`///`, `//!`).
                if i + 2 < n && (b[i + 2] == b'/' || b[i + 2] == b'!') {
                    return None;
                }
                i += 2;
                while i < n && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if c1 == b'*' {
                // Fall back on doc block comments (`/**`, `/*!`) and empty-doc edge cases (`/**/`).
                if i + 2 >= n || b[i + 2] == b'*' || b[i + 2] == b'!' {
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
        }
        if c == b'(' || c == b'[' || c == b'{' {
            let delim = match c {
                b'(' => PAREN,
                b'[' => BRACKET,
                _ => BRACE,
            };
            i += 1;
            let open_spacing = next_spacing(b, i);
            let outer = std::mem::replace(&mut cur, Vec::with_capacity(8));
            stack.push((delim, open_spacing, outer));
            continue;
        }
        if c == b')' || c == b']' || c == b'}' {
            let want = match c {
                b')' => PAREN,
                b']' => BRACKET,
                _ => BRACE,
            };
            let (delim, open_spacing, outer) = match stack.pop() {
                Some(frame) if frame.0 == want => frame,
                _ => return None,
            };
            i += 1;
            let close_spacing = next_spacing(b, i);
            let inner = std::mem::replace(&mut cur, outer);
            push_tree(
                &mut cur,
                Tree::Group { delim, open: span, close: span, open_spacing, close_spacing, stream: Rc::new(inner) },
            );
            continue;
        }
        let tok = if is_ident_start(c) {
            let lo = i;
            i += 1;
            while i < n && is_ident_cont(b[i]) {
                i += 1;
            }
            let word = &s[lo..i];
            if i < n && (b[i] == b'"' || b[i] == b'\'' || b[i] == b'#') {
                if word == "b" && b[i] == b'"' {
                    let close = scan_quoted_str(b, i, true)?;
                    let inner = &s[i + 1..close];
                    i = close + 1;
                    Tok::Lit { kind: lit::BYTE_STR, hashes: 0, sym: Txt::new(inner), suffix: None }
                } else if word == "b" && b[i] == b'\'' {
                    let close = scan_char_lit(b, i, true)?;
                    let inner = &s[i + 1..close];
                    i = close + 1;
                    Tok::Lit { kind: lit::BYTE, hashes: 0, sym: Txt::new(inner), suffix: None }
                } else if word == "r" && b[i] == b'#' && i + 1 < n && is_ident_start(b[i + 1]) {
                    let raw_lo = i + 1;
                    let mut end = raw_lo + 1;
                    while end < n && is_ident_cont(b[end]) {
                        end += 1;
                    }
                    let raw_name = &s[raw_lo..end];
                    if matches!(raw_name, "self" | "super" | "crate" | "Self" | "_") {
                        return None;
                    }
                    i = end;
                    Tok::Ident { sym: Txt::new(raw_name), raw: true }
                } else if word == "r" || word == "b" || word == "c" || word == "br" || word == "cr" || word == "k" {
                    return None;
                } else {
                    Tok::Ident { sym: Txt::new(word), raw: false }
                }
            } else {
                Tok::Ident { sym: Txt::new(word), raw: false }
            }
        } else if is_digit(c) {
            let lo = i;
            let (kind, num_end, tok_end) = scan_number(b, lo)?;
            let sym = Txt::new(&s[lo..num_end]);
            let suffix = if tok_end > num_end { Some(Txt::new(&s[num_end..tok_end])) } else { None };
            i = tok_end;
            Tok::Lit { kind, hashes: 0, sym, suffix }
        } else if c == b'"' {
            let close = scan_quoted_str(b, i, false)?;
            let inner = &s[i + 1..close];
            i = close + 1;
            Tok::Lit { kind: lit::STR, hashes: 0, sym: Txt::new(inner), suffix: None }
        } else if c == b'\'' {
            if let Some(close) = scan_char_lit(b, i, false) {
                let inner = &s[i + 1..close];
                i = close + 1;
                Tok::Lit { kind: lit::CHAR, hashes: 0, sym: Txt::new(inner), suffix: None }
            } else if i + 1 < n && is_ident_start(b[i + 1]) {
                let name_lo = i + 1;
                i = name_lo + 1;
                while i < n && is_ident_cont(b[i]) {
                    i += 1;
                }
                let name = &s[name_lo..i];
                if (name == "r" && i < n && b[i] == b'#') || (i < n && b[i] == b'\'') {
                    return None;
                }
                Tok::Lifetime { name: Txt::new(name), raw: false }
            } else {
                return None;
            }
        } else if is_punct(c) {
            if c == b'#' && i + 1 < n && (b[i + 1] == b'"' || b[i + 1] == b'#') {
                return None;
            }
            i += 1;
            Tok::Op(Op::ch(c))
        } else {
            return None;
        };
        let spacing = next_spacing(b, i);
        push_tree(&mut cur, Tree::Token(tok, spacing, span));
    }
    if !stack.is_empty() {
        return None;
    }
    Some(Rc::new(cur))
}
