//! Token streams as text: for `stringify!` (`tts_to_string`, rustc's token-stream printer), derives' text
//! (`tokens_to_string`, an approximation of rustc's AST printer: a space between two tokens unless one of the rules in
//! `space_between` says otherwise; `assert!` messages add the expression's shape to it, `print_expr.rs`), and the
//! tests' comparisons. Invisible groups print
//! without their parens, like rustc's.

use crate::tok::*;

fn is_word(k: u8) -> bool {
    k == kind::IDENT || k == kind::LIFETIME || kind::is_lit(k)
}

/// rustc's `space_between` for a token pair (`a` then `b`), where `b` is not the end of the stream.
pub(crate) fn space_between(t: &Toks, src: &Source, syms: &Symbols, a: usize, b: usize) -> bool {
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
    true
}

/// Prints tokens `lo..hi` of `t`.
pub fn tokens_to_string(t: &Toks, src: &Source, syms: &Symbols, lo: usize, hi: usize) -> String {
    let mut s = String::new();
    let mut prev: Option<usize> = None;
    for i in lo..hi {
        if t.flags[i] & F_INVIS != 0 || t.kind[i] == kind::DOC {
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
        if t.flags[i] & F_INVIS != 0 || t.kind[i] == kind::DOC {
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

/// One token tree of rustc's view of a token stream: a token (a run of punctuation glued into one operator, as rustc
/// lexes `::` or `=>`), or a delimited group (`lo` the open delimiter, `hi - 1` the close one).
#[derive(Clone, Copy)]
struct Tt {
    lo: usize,
    hi: usize,
    group: bool,
}

/// The token-tree printer of `stringify!`: rustc's `tts_to_string` (`print_tts`, through its pretty printer `pp`, so
/// a line over 78 columns breaks at a space as rustc's does). A space goes between two token trees when the first one's
/// spacing is `Alone` and `rustc_space_between` allows it. Spacing is what rustc's lexer gives a token: `Alone` when
/// whitespace, a comment or the end of the file follows it in its source, else joint. The transcriber of a macro gives
/// the tokens it copies from the definition `Alone` (rustc's `mbe::TokenTree::Token` keeps no spacing), but delimiters
/// keep theirs; so a token in a context other than the root's is `Alone` unless it is a delimiter. A brace group
/// prints a space inside each brace when its open brace is `Alone` and it is not empty; other delimiters never get one.
pub fn tts_to_string(t: &Toks, src: &Source, syms: &Symbols, lo: usize, hi: usize) -> String {
    let mut p = crate::pp::Printer::default();
    print_seq(&mut p, t, src, syms, lo, hi.min(t.len()));
    p.eof()
}

/// The token trees of `lo..hi`, in order (invisible `<` `>` puncts left out).
fn trees(t: &Toks, lo: usize, hi: usize) -> Vec<Tt> {
    let v = t.view();
    let mut out = vec![];
    let mut i = lo;
    while i < hi {
        let k = t.kind[i];
        if kind::is_open(k) {
            let e = group_end(&v, i, hi);
            out.push(Tt { lo: i, hi: (e + 1).min(hi), group: true });
            i = e + 1;
        } else if kind::is_close(k) || (k == kind::PUNCT && t.flags[i] & F_INVIS != 0) {
            i += 1;
        } else {
            let n = if k == kind::PUNCT { glue_len(&v, i, hi) } else { 1 };
            out.push(Tt { lo: i, hi: i + n, group: false });
            i += n;
        }
    }
    out
}

fn print_seq(p: &mut crate::pp::Printer, t: &Toks, src: &Source, syms: &Symbols, lo: usize, hi: usize) {
    let tts = trees(t, lo, hi);
    for (n, tt) in tts.iter().enumerate() {
        let alone = print_tt(p, t, src, syms, tt);
        if let Some(next) = tts.get(n + 1)
            && alone
            && rustc_space_between(t, tt, next)
        {
            p.space();
        }
    }
}

/// Prints one token tree (`print_tt`, `print_mac_common`); returns whether its spacing is `Alone`.
fn print_tt(p: &mut crate::pp::Printer, t: &Toks, src: &Source, syms: &Symbols, tt: &Tt) -> bool {
    if !tt.group {
        let mut w = String::new();
        for i in tt.lo..tt.hi {
            if t.kind[i] == kind::DOC {
                push_doc(&mut w, t, src, i);
            } else {
                push_token(&mut w, t, src, syms, i);
            }
        }
        p.word(w);
        return spacing_alone(t, src, tt.hi - 1);
    }
    let (open, close) = (tt.lo, tt.hi - 1);
    let closed = close > open && kind::is_close(t.kind[close]);
    let inner_hi = if closed { close } else { tt.hi };
    let ch = |i: usize| (t.aux[i] as u8 as char).to_string();
    if t.flags[open] & F_INVIS != 0 {
        // rustc prints an invisible delimiter as an empty word.
        p.word(String::new());
        p.ibox(0);
        print_seq(p, t, src, syms, open + 1, inner_hi);
        p.end();
        p.word(String::new());
        return true;
    }
    if t.kind[open] == kind::OPEN_BRACE {
        let space = inner_hi > open + 1 && spacing_alone(t, src, open);
        p.cbox(crate::pp::INDENT_UNIT);
        p.word("{".into());
        if space {
            p.space();
        }
        p.ibox(0);
        print_seq(p, t, src, syms, open + 1, inner_hi);
        p.end();
        // The same spacing before the closing brace (rustc's `bclose`).
        if space {
            p.break_offset_if_not_bol(1, -crate::pp::INDENT_UNIT);
        }
        p.word("}".into());
        p.end();
    } else {
        p.word(ch(open));
        p.ibox(0);
        print_seq(p, t, src, syms, open + 1, inner_hi);
        p.end();
        if closed {
            p.word(ch(close));
        }
    }
    !closed || spacing_alone(t, src, close)
}

/// Parses a doc comment token's raw bytes into `(inner, body_bytes, needed_raw_str_hashes)`.
pub(crate) fn doc_comment_parts(text: &[u8]) -> (bool, &[u8], usize) {
    let inner = text.get(2) == Some(&b'!');
    let block = text.get(1) == Some(&b'*');
    let data = if block && text.len() >= 5 { &text[3..text.len() - 2] } else { &text[3.min(text.len())..] };
    let (mut hashes, mut run) = (0usize, 0usize);
    for &c in data {
        run = match c {
            b'"' => 1,
            b'#' if run > 0 => run + 1,
            _ => 0,
        };
        hashes = hashes.max(run);
    }
    (inner, data, hashes)
}

/// A doc comment as the attribute rustc's macro input holds: `#[doc = r" text"]` (`#![doc = ..]` for an inner one).
fn push_doc(s: &mut String, t: &Toks, src: &Source, i: usize) {
    let (inner, data, hashes) = doc_comment_parts(src.text(t.lo[i], t.hi[i]));
    let data = String::from_utf8_lossy(data);
    let h = "#".repeat(hashes);
    s.push_str(if inner { "#![doc = r" } else { "#[doc = r" });
    s.push_str(&format!("{h}\"{data}\"{h}]"));
}

/// Whether token `i` has rustc's `Spacing::Alone` (see `tts_to_string`).
fn spacing_alone(t: &Toks, src: &Source, i: usize) -> bool {
    let k = t.kind[i];
    if t.flags[i] & F_ALONE != 0 || k == kind::DOC {
        return true;
    }
    if t.ctx[i] != 0 && !kind::is_open(k) && !kind::is_close(k) {
        return true;
    }
    let hi = t.hi[i] as usize;
    if t.hi[i] >= EXT_BASE || hi >= src.base.len() {
        return true;
    }
    match src.base[hi] {
        b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => true,
        b'/' => matches!(src.base.get(hi + 1), Some(b'/' | b'*')),
        _ => false,
    }
}

/// rustc's `space_between` (rustc_ast_pretty): whether two adjacent token trees may have a space between them.
fn rustc_space_between(t: &Toks, a: &Tt, b: &Tt) -> bool {
    let single =
        |tt: &Tt, c: u8| !tt.group && tt.hi == tt.lo + 1 && t.kind[tt.lo] == kind::PUNCT && t.aux[tt.lo] == c as u32;
    let punct = |tt: &Tt| !tt.group && t.kind[tt.lo] == kind::PUNCT;
    let delim = |tt: &Tt, k: u8| tt.group && t.kind[tt.lo] == k && t.flags[tt.lo] & F_INVIS == 0;
    // A plain identifier (not one substituted for `$x:ident`, which rustc keeps as `NtIdent`).
    let ident = !a.group && t.kind[a.lo] == kind::IDENT && t.flags[a.lo] & F_ALONE == 0;
    let raw = ident && t.flags[a.lo] & F_RAW != 0;
    let reserved = ident && !raw && {
        let s = t.aux[a.lo];
        s == DOLLAR_CRATE
            || (s <= concorde_lex::sym::UNDERSCORE && t.flags[a.lo] & concorde_lex::token::TokenFlags::WEAK == 0)
    };
    // `.` + NON-PUNCT: `x.y`, `tup.0`.
    if single(a, b'.') && !punct(b) {
        return false;
    }
    // NON-PUNCT + `,` `;` `.`: `foo,`, `x = 3;`, `x.y`.
    if !punct(a) && (single(b, b',') || single(b, b';') || single(b, b'.')) {
        return false;
    }
    // IDENT + `!`: `println!()`, but `if !x { .. }` keeps its space.
    if ident && single(b, b'!') && !reserved {
        return false;
    }
    // IDENT|`fn`|`Self`|`pub` + `(`: `f(3)`, `fn(x: u8)`, `Self()`, `pub(crate)`, but `let (a, b)`.
    if ident && delim(b, kind::OPEN_PAREN) {
        let s = t.aux[a.lo];
        if !reserved
            || s == concorde_lex::sym::KW_FN
            || s == concorde_lex::sym::KW_SELF_UPPER
            || s == concorde_lex::sym::KW_PUB
        {
            return false;
        }
    }
    // `#` + `[`: `#[attr]`.
    if single(a, b'#') && delim(b, kind::OPEN_BRACKET) {
        return false;
    }
    // `$` + IDENT: `$x`.
    if single(a, b'$') && !b.group && t.kind[b.lo] == kind::IDENT {
        return false;
    }
    true
}
