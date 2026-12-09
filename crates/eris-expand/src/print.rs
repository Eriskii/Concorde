//! Token streams as text: for `stringify!`, error messages, and the tests' comparisons.
//!
//! Spacing follows rustc's `tts_to_string` closely enough for `stringify!` (a space between two tokens unless one of
//! the rules in `space_between` says otherwise). Invisible groups print without their parens, like rustc's.

use crate::tok::*;

fn is_word(k: u8) -> bool {
    k == kind::IDENT || k == kind::LIFETIME || kind::is_lit(k)
}

/// rustc's `space_between` for a token pair (`a` then `b`), where `b` is not the end of the stream.
fn space_between(t: &Toks, src: &Source, syms: &Symbols, a: usize, b: usize) -> bool {
    let (ka, kb) = (t.kind[a], t.kind[b]);
    let pa = ka == kind::PUNCT;
    let ch = |i: usize| t.aux[i] as u8;
    let text = |i: usize| syms.text(src, t.aux[i]);
    // No space before `,` `;` `.` `?` `)` `]` and after `(` `[` `.` `!` (macro bang) etc.
    if kb == kind::PUNCT && matches!(ch(b), b',' | b';' | b'.' | b'?') {
        return false;
    }
    if kb == kind::CLOSE_PAREN || kb == kind::CLOSE_BRACKET {
        return false;
    }
    if ka == kind::OPEN_PAREN || ka == kind::OPEN_BRACKET {
        return false;
    }
    if pa && ch(a) == b'.' && !(t.flags[a] & F_JOINT != 0) {
        return false;
    }
    if pa && ch(a) == b'$' {
        return false;
    }
    if pa && ch(a) == b'#' && kb == kind::OPEN_BRACKET {
        return false;
    }
    if pa && ch(a) == b'#' && kb == kind::PUNCT && ch(b) == b'!' {
        return false;
    }
    if pa && ch(a) == b'!' && kb == kind::OPEN_BRACKET {
        return false;
    }
    // `foo!(..)` / `foo(..)` / `foo[..]`: no space between an identifier and an open paren or bracket.
    if ka == kind::IDENT
        && (kb == kind::OPEN_PAREN || kb == kind::OPEN_BRACKET)
        && !matches!(text(a), b"if" | b"match" | b"while" | b"in" | b"return" | b"else" | b"for" | b"let")
    {
        return false;
    }
    if ka == kind::IDENT && kb == kind::PUNCT && ch(b) == b'!' && t.flags[b] & F_JOINT == 0 {
        // macro call bang: `foo!`
        return false;
    }
    if pa && ch(a) == b'!' && (kb == kind::OPEN_PAREN || kb == kind::OPEN_BRACE) {
        return false;
    }
    if pa && ch(a) == b':' && t.flags[a] & F_JOINT != 0 && kb == kind::PUNCT && ch(b) == b':' {
        return false;
    }
    if pa && t.flags[a] & F_JOINT != 0 && kb == kind::PUNCT {
        return false;
    }
    if pa
        && ch(a) == b':'
        && a > 0
        && t.kind[a - 1] == kind::PUNCT
        && ch(a - 1) == b':'
        && t.flags[a - 1] & F_JOINT != 0
    {
        return false;
    }
    if is_word(ka)
        && kb == kind::PUNCT
        && ch(b) == b':'
        && t.flags[b] & F_JOINT != 0
        && b + 1 < t.len()
        && ch(b + 1) == b':'
    {
        return false;
    }
    let _ = kb;
    true
}

/// Prints tokens `lo..hi` of `t`.
pub fn tokens_to_string(t: &Toks, src: &Source, syms: &Symbols, lo: usize, hi: usize) -> String {
    let mut s = String::new();
    let mut prev: Option<usize> = None;
    for i in lo..hi {
        if t.flags[i] & F_INVIS != 0 {
            continue;
        }
        if let Some(p) = prev
            && space_between(t, src, syms, p, i)
        {
            s.push(' ');
        }
        push_token(&mut s, t, src, syms, i);
        prev = Some(i);
    }
    s
}

pub fn push_token(s: &mut String, t: &Toks, src: &Source, syms: &Symbols, i: usize) {
    match t.kind[i] {
        kind::IDENT => {
            if t.aux[i] == DOLLAR_CRATE {
                s.push_str("$crate");
                return;
            }
            if t.flags[i] & F_RAW != 0 {
                s.push_str("r#");
            }
            s.push_str(&String::from_utf8_lossy(syms.text(src, t.aux[i])));
        }
        kind::LIFETIME => {
            s.push('\'');
            if t.flags[i] & F_RAW != 0 {
                s.push_str("r#");
            }
            s.push_str(&String::from_utf8_lossy(syms.text(src, t.aux[i])));
        }
        kind::PUNCT
        | kind::OPEN_PAREN
        | kind::CLOSE_PAREN
        | kind::OPEN_BRACKET
        | kind::CLOSE_BRACKET
        | kind::OPEN_BRACE
        | kind::CLOSE_BRACE => s.push(t.aux[i] as u8 as char),
        _ => s.push_str(&String::from_utf8_lossy(src.text(t.lo[i], t.hi[i]))),
    }
}

/// Compact form for comparisons: every token separated by one space, invisible groups dropped.
pub fn normalized(t: &Toks, src: &Source, syms: &Symbols, lo: usize, hi: usize) -> String {
    let mut s = String::new();
    for i in lo..hi {
        if t.flags[i] & F_INVIS != 0 {
            continue;
        }
        let glued = i > lo && t.kind[i] == kind::PUNCT && t.kind[i - 1] == kind::PUNCT && t.flags[i - 1] & F_JOINT != 0;
        if !s.is_empty() && !glued {
            s.push(' ');
        }
        push_token(&mut s, t, src, syms, i);
    }
    s
}
