//! What the host asks the compiler while a macro runs: `TokenStream::from_str` and `Literal::from_str` (lexed with the
//! expander's lexer, exactly as source text), where a span is (`Span::line`, `column`, `file`, `source_text`,
//! `byte_range`), and whether a non-ASCII string is an identifier.

use super::*;
use crate::driver::Expander;
use crate::tok::*;
use concorde_lex::TokenFlags;

/// Incremental cursor for `Services::span_info`, turning repeated same-file `Span::line`/`column` queries from
/// O(file_size) full-file newline rescans + path formatting into O(delta) / O(1).
struct SpanCursor {
    file: u32,
    pos: usize,
    line: u32,
    line_start: usize,
    display: String,
    local: String,
}

/// The expander answering the host while the macro invoked at `node` runs.
pub(crate) struct Services<'a> {
    pub ex: &'a mut Expander,
    pub node: u32,
    span_cursor: Option<SpanCursor>,
}

impl<'a> Services<'a> {
    #[inline]
    pub(crate) fn new(ex: &'a mut Expander, node: u32) -> Self {
        Self { ex, node, span_cursor: None }
    }
}

/// Fast zero-lexer-allocation ASCII scanner for `TokenStream::from_str` (`Services::lex`), returning `None` to fall
/// back to `CpuLexer::lex_blocking` on any non-ASCII byte, comment, char literal, raw lifetime/string, escape, hex/
/// octal/binary/float literal, or unusual character. Handles common ASCII lifetimes (`'a`, `'w`, `'static`, `'_`) and
/// ASCII raw identifiers (`r#type`, `r#in`). Output is 100% identical to `lex_toks_slow`.
pub(super) fn lex_toks_ascii_fast(text: &str, span: PmSpan) -> Option<Result<Vec<PmTok>, String>> {
    let b = text.as_bytes();
    let n = b.len();
    let mut out: Vec<PmTok> = Vec::with_capacity((n / 3).max(4));
    let mut i = 0usize;
    let mut delims: Vec<u8> = Vec::new();
    let mut prev_hi = usize::MAX;
    while i < n {
        let c = b[i];
        // ASCII whitespace (`concorde_lex::cpu::cls`: `b' ' | 9..=13`).
        if c == b' ' || (9..=13).contains(&c) {
            i += 1;
            continue;
        }
        let tok_lo = i;
        let tok = if c == b'r'
            && i + 2 < n
            && b[i + 1] == b'#'
            && (b[i + 2].is_ascii_alphabetic() || b[i + 2] == b'_')
        {
            i += 3;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if i < n && b[i] >= 0x80 {
                return None;
            }
            PmTok { tag: tag::IDENT, raw: true, text: text[tok_lo + 2..i].to_owned(), span, ..Default::default() }
        } else if c.is_ascii_alphabetic() || c == b'_' {
            i += 1;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let s = &text[tok_lo..i];
            if i < n
                && matches!(b[i], b'"' | b'\'' | b'#')
                && matches!(s, "r" | "b" | "c" | "br" | "cr" | "k")
            {
                return None;
            }
            if i < n && b[i] >= 0x80 {
                return None;
            }
            PmTok { tag: tag::IDENT, text: s.to_owned(), span, ..Default::default() }
        } else if c == b'\'' {
            let j = i + 1;
            if j >= n || !(b[j].is_ascii_alphabetic() || b[j] == b'_') {
                return None;
            }
            if b[j] == b'r' && j + 1 < n && b[j + 1] == b'#' {
                return None;
            }
            let mut e = j + 1;
            while e < n && (b[e].is_ascii_alphanumeric() || b[e] == b'_') {
                e += 1;
            }
            if e < n && (b[e] == b'\'' || b[e] >= 0x80) {
                return None;
            }
            i = e;
            PmTok { tag: tag::LIFETIME, text: text[j..e].to_owned(), span, ..Default::default() }
        } else if c.is_ascii_digit() {
            if c == b'0' && i + 1 < n && matches!(b[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
                return None;
            }
            i += 1;
            while i < n && (b[i].is_ascii_digit() || b[i] == b'_') {
                i += 1;
            }
            if i < n && (b[i] == b'.' || b[i] == b'e' || b[i] == b'E' || b[i] >= 0x80) {
                return None;
            }
            let num_end = i;
            let suffix = if i < n && (b[i].is_ascii_alphabetic() || b[i] == b'_') {
                let suf_lo = i;
                i += 1;
                while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                if i < n && b[i] >= 0x80 {
                    return None;
                }
                Some(text[suf_lo..i].to_owned())
            } else {
                None
            };
            PmTok {
                tag: tag::LIT,
                kind: 2,
                hashes: 0,
                text: text[tok_lo..num_end].to_owned(),
                suffix,
                span,
                ..Default::default()
            }
        } else if c == b'"' {
            i += 1;
            while i < n && b[i] != b'"' {
                if b[i] == b'\\' || b[i] == b'\r' || b[i] >= 0x80 {
                    return None;
                }
                i += 1;
            }
            if i >= n {
                return None;
            }
            let str_end = i;
            i += 1;
            if i < n && (b[i].is_ascii_alphabetic() || b[i] == b'_' || b[i] >= 0x80) {
                return None;
            }
            PmTok {
                tag: tag::LIT,
                kind: 4,
                hashes: 0,
                text: text[tok_lo + 1..str_end].to_owned(),
                span,
                ..Default::default()
            }
        } else if matches!(c, b'(' | b'[' | b'{') {
            i += 1;
            let d = match c {
                b'(' => delim::PAREN,
                b'[' => delim::BRACKET,
                _ => delim::BRACE,
            };
            delims.push(d);
            PmTok { tag: tag::OPEN, kind: d, span, ..Default::default() }
        } else if matches!(c, b')' | b']' | b'}') {
            i += 1;
            let expected = match c {
                b')' => delim::PAREN,
                b']' => delim::BRACKET,
                _ => delim::BRACE,
            };
            match delims.pop() {
                Some(d) if d == expected => {}
                Some(_) => return Some(Err(format!("mismatched closing delimiter: `{}`", &text[tok_lo..i]))),
                None => return Some(Err(format!("unexpected closing delimiter: `{}`", &text[tok_lo..i]))),
            }
            PmTok { tag: tag::CLOSE, span, ..Default::default() }
        } else if c == b'/' {
            if i + 1 < n && matches!(b[i + 1], b'/' | b'*') {
                return None;
            }
            i += 1;
            PmTok { tag: tag::OP, text: "/".to_owned(), span, ..Default::default() }
        } else if matches!(
            c,
            b';' | b',' | b'.' | b'@' | b'#' | b'~' | b'?' | b':' | b'$' | b'=' | b'!' | b'<' | b'>' | b'-' | b'&'
                | b'|' | b'+' | b'*' | b'^' | b'%'
        ) {
            if c == b'#' && i + 1 < n && matches!(b[i + 1], b'"' | b'#') {
                return None;
            }
            i += 1;
            PmTok { tag: tag::OP, text: text[tok_lo..i].to_owned(), span, ..Default::default() }
        } else {
            return None;
        };
        if let Some(prev) = out.last_mut() {
            prev.spacing = if prev_hi == tok_lo {
                if tok.tag == tag::OP { spacing::JOINT } else { spacing::JOINT_HIDDEN }
            } else {
                spacing::ALONE
            };
        }
        prev_hi = i;
        out.push(tok);
    }
    if let Some(last) = out.last_mut() {
        last.spacing = spacing::ALONE;
    }
    if !delims.is_empty() {
        return Some(Err("unclosed delimiter".into()));
    }
    Some(Ok(out))
}

/// `text`'s tokens as `PmTok`s (spans `span`), or the lexer's complaint.
fn lex_toks(ex: &mut Expander, text: &str, span: PmSpan) -> Result<Vec<PmTok>, String> {
    if let Some(r) = lex_toks_ascii_fast(text, span) {
        return r;
    }
    lex_toks_slow(ex, text, span)
}

/// Full `CpuLexer` path for `lex_toks` (handles non-ASCII, comments, raw strings/idents, lifetimes, chars, floats).
fn lex_toks_slow(ex: &mut Expander, text: &str, span: PmSpan) -> Result<Vec<PmTok>, String> {
    let b = text.as_bytes();
    let out = ex.lexer_for(b.len()).lex_blocking(b, &[0, b.len() as u32])?;
    let n = out.token_count();
    let (kd, fl, lo, hi, aux) = (out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let mut v = Vec::with_capacity(n);
    let mut delims: Vec<u8> = Vec::new();
    for i in 0..n {
        let s = &text[lo[i] as usize..hi[i] as usize];
        let mut t = PmTok { span, ..Default::default() };
        match kd[i] {
            kind::IDENT => {
                t.tag = tag::IDENT;
                t.raw = fl[i] & TokenFlags::RAW != 0;
                t.text = s.strip_prefix("r#").filter(|_| t.raw).unwrap_or(s).to_string();
            }
            kind::LIFETIME => {
                t.tag = tag::LIFETIME;
                t.raw = fl[i] & TokenFlags::RAW != 0;
                let s = &s[1..];
                t.text = s.strip_prefix("r#").filter(|_| t.raw).unwrap_or(s).to_string();
            }
            kind::PUNCT => {
                t.tag = tag::OP;
                t.text = s.to_string();
            }
            kind::OPEN_PAREN | kind::OPEN_BRACKET | kind::OPEN_BRACE => {
                t.tag = tag::OPEN;
                t.kind = match kd[i] {
                    kind::OPEN_PAREN => delim::PAREN,
                    kind::OPEN_BRACKET => delim::BRACKET,
                    _ => delim::BRACE,
                };
                delims.push(t.kind);
            }
            kind::CLOSE_PAREN | kind::CLOSE_BRACKET | kind::CLOSE_BRACE => {
                t.tag = tag::CLOSE;
                let expected = match kd[i] {
                    kind::CLOSE_PAREN => delim::PAREN,
                    kind::CLOSE_BRACKET => delim::BRACKET,
                    _ => delim::BRACE,
                };
                match delims.pop() {
                    Some(d) if d == expected => {}
                    Some(_) => return Err(format!("mismatched closing delimiter: `{s}`")),
                    None => return Err(format!("unexpected closing delimiter: `{s}`")),
                }
            }
            kind::DOC => {
                t.tag = tag::DOC;
                t.raw = fl[i] & TokenFlags::DOC_INNER != 0;
                t.block = fl[i] & TokenFlags::DOC_BLOCK != 0;
                let body = if t.block { s.get(3..s.len().saturating_sub(2)) } else { s.get(3..) };
                t.text = body.unwrap_or("").to_string();
            }
            kind::ERROR => return Err(format!("cannot lex `{s}`")),
            k => {
                let suffix_len = if aux[i] != NO_SYM { suffix_len(k, s) } else { 0 };
                let (lk, hashes, sym) = super::input::literal_parts(super::input::lit_kind(k), s, suffix_len);
                t.tag = tag::LIT;
                t.kind = lk;
                t.hashes = hashes;
                t.text = sym;
                t.suffix = (suffix_len > 0).then(|| s[s.len() - suffix_len..].to_string());
            }
        }
        t.spacing = if i + 1 < n && hi[i] == lo[i + 1] {
            if kd[i + 1] == kind::PUNCT { spacing::JOINT } else { spacing::JOINT_HIDDEN }
        } else {
            spacing::ALONE
        };
        v.push(t);
    }
    if !delims.is_empty() {
        return Err("unclosed delimiter".into());
    }
    Ok(v)
}

/// The length of a literal's suffix (`s` has one): after the closing quote, or the identifier characters a number
/// ends with that are not digits of it.
fn suffix_len(k: u8, s: &str) -> usize {
    match k {
        kind::LIT_INT | kind::LIT_FLOAT => {
            let hex = s.starts_with("0x") || s.starts_with("0X");
            let b = s.as_bytes();
            let mut i = if hex
                || s.starts_with("0o")
                || s.starts_with("0O")
                || s.starts_with("0b")
                || s.starts_with("0B")
            {
                2
            } else {
                0
            };
            while i < b.len() {
                let c = b[i];
                let digit = c.is_ascii_digit() || c == b'_' || (hex && c.is_ascii_hexdigit());
                // An exponent of a decimal number: `e`/`E` followed by digits or a sign.
                let exp = !hex
                    && (c == b'e' || c == b'E')
                    && b.get(i + 1).is_some_and(|&d| d.is_ascii_digit() || d == b'+' || d == b'-' || d == b'_');
                if digit || c == b'.' || exp {
                    i += if exp && matches!(b.get(i + 1), Some(b'+') | Some(b'-')) { 2 } else { 1 };
                    continue;
                }
                break;
            }
            s.len() - i
        }
        _ => s.len() - s.rfind(['"', '\'']).map_or(s.len(), |i| i + 1),
    }
}

/// `text`'s source bytes as a string, when the span is in a loaded file.
pub fn span_text(ex: &Expander, s: PmSpan) -> Option<String> {
    if s.file == NO_FILE || s.lo > s.hi || s.hi as usize > ex.src.base.len() {
        return None;
    }
    std::str::from_utf8(&ex.src.base[s.lo as usize..s.hi as usize]).ok().map(str::to_string)
}

impl PmServices for Services<'_> {
    fn lex(&mut self, text: &str, span: PmSpan) -> Result<Vec<PmTok>, String> {
        lex_toks(self.ex, text, span)
    }

    fn literal(&mut self, text: &str) -> Result<(u8, u8, String, Option<String>), String> {
        let span = PmSpan::default();
        let v = lex_toks(self.ex, text, span).map_err(|_| "cannot parse string into literal".to_string())?;
        let bad = || "cannot parse string into literal".to_string();
        match v.as_slice() {
            [t] if t.tag == tag::LIT => Ok((t.kind, t.hashes, t.text.clone(), t.suffix.clone())),
            [m, t] if m.tag == tag::OP && m.text == "-" && t.tag == tag::LIT && (t.kind == 2 || t.kind == 3) => {
                Ok((t.kind, t.hashes, format!("-{}", t.text), t.suffix.clone()))
            }
            _ => Err(bad()),
        }
    }

    fn span_info(&mut self, s: PmSpan) -> PmSpanInfo {
        let ex = &*self.ex;
        let Some(f) = ex.files.get(s.file as usize).filter(|_| s.file != NO_FILE) else {
            return PmSpanInfo { line: 1, col: 1, ..Default::default() };
        };
        let start = f.start as usize;
        let lo = (s.lo as usize).clamp(start, ex.src.base.len());
        let (line, line_start, display, local) = match self.span_cursor.as_mut() {
            Some(c) if c.file == s.file => {
                if lo >= c.pos {
                    let delta = &ex.src.base[c.pos..lo];
                    let dn = crate::driver::files::newlines(delta) as u32;
                    if dn > 0 {
                        c.line += dn;
                        c.line_start = c.pos + delta.iter().rposition(|&b| b == b'\n').unwrap() + 1;
                    }
                    c.pos = lo;
                } else if lo >= c.line_start {
                    // Same line in reverse order (`span.end()` then `span.start()`): zero bytes scanned.
                    c.pos = lo;
                } else {
                    let before = &ex.src.base[start..lo];
                    c.line = 1 + crate::driver::files::newlines(before) as u32;
                    c.line_start = start + before.iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1);
                    c.pos = lo;
                }
                (c.line, c.line_start, c.display.clone(), c.local.clone())
            }
            _ => {
                let before = &ex.src.base[start..lo];
                let line = 1 + crate::driver::files::newlines(before) as u32;
                let line_start = start + before.iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1);
                let display = ex.display_path(&f.path);
                let local = f.path.to_string_lossy().into_owned();
                self.span_cursor = Some(SpanCursor {
                    file: s.file,
                    pos: lo,
                    line,
                    line_start,
                    display: display.clone(),
                    local: local.clone(),
                });
                (line, line_start, display, local)
            }
        };
        let tail = &ex.src.base[line_start..lo];
        let col = 1 + if tail.is_ascii() {
            tail.len() as u32
        } else {
            String::from_utf8_lossy(tail).chars().count() as u32
        };
        PmSpanInfo {
            file: display,
            local: Some(local),
            line,
            col,
            byte_lo: s.lo.saturating_sub(f.start),
            byte_hi: s.hi.saturating_sub(f.start),
            text: span_text(ex, s),
        }
    }

    fn ident(&mut self, text: &str) -> Option<String> {
        let b = text.as_bytes();
        if !b.is_empty()
            && (b[0].is_ascii_alphabetic() || b[0] == b'_')
            && b[1..].iter().all(|&c| c.is_ascii_alphanumeric() || c == b'_')
        {
            return Some(text.to_owned());
        }
        let v = lex_toks(self.ex, text, PmSpan::default()).ok()?;
        (v.len() == 1 && v[0].tag == tag::IDENT && !v[0].raw).then(|| text.to_string())
    }

    fn expand_expr(&mut self, toks: &[PmTok]) -> Option<Vec<PmTok>> {
        let ex = &mut *self.ex;
        let krate = if self.node == crate::arena::NONE { 0 } else { ex.crate_of(self.node) };
        // Scratch tokens, dropped before the answer: the invocation's own output must follow the tokens before it.
        let scratch = ex.toks.len();
        let r = expand_expr_in(ex, self.node, krate, toks);
        ex.truncate_toks(scratch);
        ex.last_format = None;
        r
    }

    fn set_node(&mut self, node: u32) {
        self.node = node;
    }

    fn span_parent(&mut self, s: PmSpan) -> Option<PmSpan> {
        let ex = &*self.ex;
        let c = *ex.hyg.ctx.get(s.ctx as usize).filter(|_| s.ctx != 0)?;
        let e = *ex.hyg.expn.get(c.expn as usize)?;
        let lo = e.call_tok as usize;
        if lo >= ex.toks.len() {
            return None;
        }
        // rustc's call site is the whole invocation: `path!(..)` through its closing delimiter, else (an attribute's
        // or a derive's path) the path token.
        let a = ex.pm_span(lo);
        let b = ex.pm_span(invocation_end(ex, lo));
        let hi = if b.file == a.file && b.hi > a.hi { b.hi } else { a.hi };
        Some(PmSpan { lo: a.lo, hi, ctx: e.call_ctx, file: a.file })
    }
}

/// `Services::expand_expr` in the token buffer: `toks` appended, their macro calls expanded.
fn expand_expr_in(ex: &mut Expander, node: u32, krate: u16, toks: &[PmTok]) -> Option<Vec<PmTok>> {
    let (mut lo, mut hi) = ex.pm_append(toks, krate).ok()?;
    // A macro call: expanded, and its output again while it is one (`concat!`, `stringify!`, `env!`, `line!`,
    // `macro_rules!` macros; not proc macros, whose host is busy running the macro that asks).
    for _ in 0..EXPAND_EXPR_DEPTH {
        let Some(c) = call_in(ex, lo, hi) else { break };
        let m = ex.resolve_path(node, &c.segs, c.global)?;
        let builtin = ex.macros[m as usize].builtin;
        if ex.pm_is(m) || (builtin != 0 && crate::builtins::is_item(builtin)) {
            return None;
        }
        let start = ex.toks.len();
        let call = crate::builtins::Call { node, args: c.args, path_tok: c.path_tok };
        ex.expand_call(m, &call, None, false).ok()?;
        (lo, hi) = (start, ex.toks.len());
    }
    // A literal, through invisible groups, or a negative number.
    let mut out = ex.pm_tokens(&[super::input::Piece::Run(lo, hi)]);
    while out.len() >= 2
        && out[0].tag == tag::OPEN
        && out[0].kind == delim::NONE
        && out.last().is_some_and(|t| t.tag == tag::CLOSE)
    {
        out.pop();
        out.remove(0);
    }
    // As rustc makes them: the literal `Alone`, a minus before it `JointHidden`.
    match out.as_mut_slice() {
        [t] if t.tag == tag::LIT => t.spacing = spacing::ALONE,
        [m, t] if m.tag == tag::OP && m.text == "-" && t.tag == tag::LIT && (t.kind == 2 || t.kind == 3) => {
            m.spacing = spacing::JOINT_HIDDEN;
            t.spacing = spacing::ALONE;
        }
        _ => return None,
    }
    Some(out)
}

/// Expansions `expand_expr` follows at most (a macro whose output calls itself).
const EXPAND_EXPR_DEPTH: usize = 128;

/// A call `path ! (..)`: its path's segments (symbol, token), whether the path is global, its path token and its
/// arguments' tokens.
struct CallIn {
    segs: Vec<(u32, u32)>,
    global: bool,
    path_tok: u32,
    args: (usize, usize),
}

/// The call that tokens `lo..hi` are (through invisible groups).
fn call_in(ex: &Expander, lo: usize, hi: usize) -> Option<CallIn> {
    let (lo, hi) = ex.strip_invis_parens(lo, hi);
    let (segs, global, open) = crate::builtins::lit::call_path(ex, lo, hi)?;
    let path_tok = segs[0].1;
    Some(CallIn { segs, global, path_tok, args: (open + 1, hi - 1) })
}

/// The last token of the invocation whose path starts at token `lo`: the closing delimiter of `path ! (..)`, else `lo`.
fn invocation_end(ex: &Expander, lo: usize) -> usize {
    let t = &ex.toks;
    let n = t.len();
    let mut i = lo;
    // The path: `a::b::c`.
    while i < n && t.kind[i] == kind::IDENT {
        i += 1;
        if i + 2 < n && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.aux[i + 1] == b':' as u32 {
            i += 2;
        } else {
            break;
        }
    }
    if i + 1 >= n || t.kind[i] != kind::PUNCT || t.aux[i] != b'!' as u32 || !kind::is_open(t.kind[i + 1]) {
        return lo;
    }
    let end = group_end(&t.view(), i + 1, n);
    if end < n { end } else { lo }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::ExpandInput;

    #[test]
    fn ascii_fast_lex_matches_cpu_lexer_bit_for_bit() {
        let mut ex = Expander::new(ExpandInput {
            toks: Toks::default(),
            src: Source::new(vec![]),
            syms: Symbols::default(),
            arena: crate::arena::Arena::default(),
            crates: vec![],
        });
        let span = PmSpan { lo: 10, hi: 20, ctx: 3, file: 1 };
        let fast_cases = [
            "",
            "pub",
            "::core::option::Option<usize>",
            "#[inline] pub fn foo<T>(x: &T) -> Result<u32, ()> { let y = 42_usize + 1 / 2; \"hello world\" }",
            "fn query<'w, 's>(x: &'w r#type, y: &'static r#in) -> &'_ () { r#match }",
            "'a",
            "'static",
            "'_",
            "r#type",
            "a+b-c*d%e==f!=g<=h>=i&&j||k!l?m@n$o~p^q;",
            "-42u32",
            "0_i64",
            "\"\"",
            "(a[b{c}])",
            "foo)",
            "(unclosed",
            "(]",
            "{)",
            "[}",
            "((])",
        ];
        for s in fast_cases {
            let fast = lex_toks_ascii_fast(s, span).expect("expected ASCII fast path");
            let slow = lex_toks_slow(&mut ex, s, span);
            assert_eq!(fast, slow, "mismatch on `{s}`");
        }
        for bad in ["(]", "{)", "[}", "((])", "(/*c*/]"] {
            assert!(lex_toks(&mut ex, bad, span).is_err(), "expected delimiter error on `{bad}`");
        }
        for (lit, exp_text, exp_suf) in [
            ("0B101u32", "0B101", Some("u32")),
            ("0O77usize", "0O77", Some("usize")),
            ("0b101_i64", "0b101_", Some("i64")),
            ("0XFFu8", "0XFF", Some("u8")),
        ] {
            let toks = lex_toks(&mut ex, lit, span).expect("uppercase radix literal");
            assert_eq!(toks.len(), 1);
            assert_eq!(toks[0].tag, tag::LIT);
            assert_eq!(toks[0].text, exp_text, "bad text for `{lit}`");
            assert_eq!(toks[0].suffix.as_deref(), exp_suf, "bad suffix for `{lit}`");
        }
        let fallback_cases = [
            "r\"raw\"",
            "r#\"raw\"#",
            "b\"bytes\"",
            "c\"cstr\"",
            "'a'",
            "'ab'",
            "'r#foo",
            "'0",
            "0x10",
            "1.5",
            "1e5",
            "0..10",
            "\"esc\\n\"",
            "// comment\nfoo",
            "/* block */ bar",
            "café",
        ];
        for s in fallback_cases {
            assert!(lex_toks_ascii_fast(s, span).is_none(), "expected fallback on `{s}`");
        }
    }

    #[test]
    fn wave122_span_info_cursor_matches_full_scan() {
        let f0 = "line1 abc\nline2 café\nline3 xyz\n";
        let f1 = "second\nfile\nhere";
        let mut base = Vec::new();
        base.extend_from_slice(f0.as_bytes());
        let f1_start = base.len() as u32;
        base.extend_from_slice(f1.as_bytes());

        let mut ex = Expander::new(ExpandInput {
            toks: Toks::default(),
            src: Source::new(base),
            syms: Symbols::default(),
            arena: crate::arena::Arena::default(),
            crates: vec![],
        });
        ex.files.push(crate::driver::FileMeta { path: std::path::PathBuf::from("a.rs"), start: 0 });
        ex.files.push(crate::driver::FileMeta { path: std::path::PathBuf::from("b.rs"), start: f1_start });

        // Exercise forward jumps, same-line backward (`end` -> `start`), earlier-line backward, UTF-8 col, and cross-file.
        let queries = [
            PmSpan { lo: 0, hi: 5, ctx: 0, file: 0 },
            PmSpan { lo: 6, hi: 9, ctx: 0, file: 0 },
            PmSpan { lo: 2, hi: 4, ctx: 0, file: 0 },
            PmSpan { lo: 16, hi: 21, ctx: 0, file: 0 }, // "café" on line 2
            PmSpan { lo: 20, hi: 21, ctx: 0, file: 0 }, // after multi-byte char
            PmSpan { lo: 10, hi: 15, ctx: 0, file: 0 }, // same line backward
            PmSpan { lo: 28, hi: 31, ctx: 0, file: 0 }, // line 3
            PmSpan { lo: 4, hi: 5, ctx: 0, file: 0 },   // earlier line backward
            PmSpan { lo: f1_start + 7, hi: f1_start + 11, ctx: 0, file: 1 }, // file 1 line 2
            PmSpan { lo: f1_start + 12, hi: f1_start + 16, ctx: 0, file: 1 }, // file 1 line 3
            PmSpan { lo: 16, hi: 21, ctx: 0, file: 0 }, // back to file 0
        ];

        let mut cached = Services::new(&mut ex, crate::arena::NONE);
        let got: Vec<PmSpanInfo> = queries.iter().map(|&sp| cached.span_info(sp)).collect();
        drop(cached);

        for (&sp, g) in queries.iter().zip(&got) {
            let ref_info = Services::new(&mut ex, crate::arena::NONE).span_info(sp);
            assert_eq!(g.file, ref_info.file);
            assert_eq!(g.local, ref_info.local);
            assert_eq!(g.line, ref_info.line);
            assert_eq!(g.col, ref_info.col);
            assert_eq!(g.byte_lo, ref_info.byte_lo);
            assert_eq!(g.byte_hi, ref_info.byte_hi);
            assert_eq!(g.text, ref_info.text);
        }
    }
}
