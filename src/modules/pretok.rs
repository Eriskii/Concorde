//! Lossless token-level preprocessor lexer, attribute stripper, renderer, and cursor helpers.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokKind {
    Ident,
    Int,
    String,
    Char,
    Lifetime,
    Punct,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreTok {
    pub kind: PreTokKind,
    pub text: String,
    pub span_start: usize,
    pub span_end: usize,
}

impl PreTok {
    pub(crate) fn synth(kind: PreTokKind, text: impl Into<String>) -> Self {
        Self { kind, text: text.into(), span_start: 0, span_end: 0 }
    }

    pub(crate) fn ident(name: impl Into<String>) -> Self {
        Self::synth(PreTokKind::Ident, name)
    }

    pub(crate) fn punct(p: &str) -> Self {
        Self::synth(PreTokKind::Punct, p)
    }

    pub(crate) fn is_ident(&self, s: &str) -> bool {
        self.kind == PreTokKind::Ident && self.text == s
    }

    pub(crate) fn is_punct(&self, s: &str) -> bool {
        self.kind == PreTokKind::Punct && self.text == s
    }
}

pub(crate) fn is_ident_start_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

pub(crate) fn is_ident_cont_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(crate) fn escape_as_rust_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Tokenize UTF-8 Rust source into preprocessing tokens, stripping line & nested block comments
/// and normalizing raw strings (`r"..."`, `r#"..."#`) into standard escaped string literals.
pub fn lex_pre_tokens(src: &str) -> Result<Vec<PreTok>, String> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n / 4);
    let mut p = 0usize;

    while p < n {
        let c = bytes[p];
        if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
            p += 1;
            continue;
        }

        // Line & nested block comments
        if c == b'/' && p + 1 < n {
            if bytes[p + 1] == b'/' {
                p += 2;
                while p < n && bytes[p] != b'\n' {
                    p += 1;
                }
                continue;
            }
            if bytes[p + 1] == b'*' {
                p += 2;
                let mut depth = 1usize;
                while p < n && depth > 0 {
                    if bytes[p] == b'/' && p + 1 < n && bytes[p + 1] == b'*' {
                        depth += 1;
                        p += 2;
                    } else if bytes[p] == b'*' && p + 1 < n && bytes[p + 1] == b'/' {
                        depth -= 1;
                        p += 2;
                    } else {
                        p += 1;
                    }
                }
                if depth != 0 {
                    return Err("unterminated block comment".to_string());
                }
                continue;
            }
        }

        // Raw byte string literal `br"..."` or `br#"..."#` -> normalized to `b"..."`
        if c == b'b' && p + 2 < n && bytes[p + 1] == b'r' && (bytes[p + 2] == b'"' || bytes[p + 2] == b'#') {
            let start = p;
            let mut q = p + 2;
            let mut hashes = 0usize;
            while q < n && bytes[q] == b'#' {
                hashes += 1;
                q += 1;
            }
            if q < n && bytes[q] == b'"' {
                q += 1;
                let content_start = q;
                let mut closed = None;
                while q < n {
                    if bytes[q] == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes && q + 1 + matched < n && bytes[q + 1 + matched] == b'#' {
                            matched += 1;
                        }
                        if matched == hashes {
                            closed = Some((q, q + 1 + hashes));
                            break;
                        }
                    }
                    q += 1;
                }
                let Some((content_end, next_p)) = closed else {
                    return Err("unterminated raw byte string literal".to_string());
                };
                let mut normalized = String::with_capacity(content_end - content_start + 3);
                normalized.push('b');
                normalized.push_str(&escape_as_rust_string(&src[content_start..content_end]));
                out.push(PreTok { kind: PreTokKind::String, text: normalized, span_start: start, span_end: next_p });
                p = next_p;
                continue;
            }
        }

        // Byte string literal `b"..."`
        if c == b'b' && p + 1 < n && bytes[p + 1] == b'"' {
            let start = p;
            p += 2;
            let mut closed = false;
            while p < n {
                if bytes[p] == b'\\' && p + 1 < n {
                    p += 2;
                } else if bytes[p] == b'"' {
                    p += 1;
                    closed = true;
                    break;
                } else {
                    p += 1;
                }
            }
            if !closed {
                return Err("unterminated byte string literal".to_string());
            }
            out.push(PreTok {
                kind: PreTokKind::String,
                text: src[start..p].to_string(),
                span_start: start,
                span_end: p,
            });
            continue;
        }

        // Raw string literal `r"..."` or `r#"..."#`
        if c == b'r' && p + 1 < n && (bytes[p + 1] == b'"' || bytes[p + 1] == b'#') {
            let start = p;
            let mut q = p + 1;
            let mut hashes = 0usize;
            while q < n && bytes[q] == b'#' {
                hashes += 1;
                q += 1;
            }
            if q < n && bytes[q] == b'"' {
                q += 1;
                let content_start = q;
                let mut closed = None;
                while q < n {
                    if bytes[q] == b'"' {
                        let mut matched = 0usize;
                        while matched < hashes && q + 1 + matched < n && bytes[q + 1 + matched] == b'#' {
                            matched += 1;
                        }
                        if matched == hashes {
                            closed = Some((q, q + 1 + hashes));
                            break;
                        }
                    }
                    q += 1;
                }
                let Some((content_end, next_p)) = closed else {
                    return Err("unterminated raw string literal".to_string());
                };
                let normalized = escape_as_rust_string(&src[content_start..content_end]);
                out.push(PreTok { kind: PreTokKind::String, text: normalized, span_start: start, span_end: next_p });
                p = next_p;
                continue;
            }
        }

        // Standard string literal `"..."`
        if c == b'"' {
            let start = p;
            p += 1;
            let mut closed = false;
            while p < n {
                if bytes[p] == b'\\' && p + 1 < n {
                    p += 2;
                } else if bytes[p] == b'"' {
                    p += 1;
                    closed = true;
                    break;
                } else {
                    p += 1;
                }
            }
            if !closed {
                return Err("unterminated string literal".to_string());
            }
            out.push(PreTok {
                kind: PreTokKind::String,
                text: src[start..p].to_string(),
                span_start: start,
                span_end: p,
            });
            continue;
        }

        // Byte char literal (`b'a'`, `b'\n'`, `b'\x41'`)
        if c == b'b' && p + 1 < n && bytes[p + 1] == b'\'' {
            let start = p;
            if p + 6 < n
                && bytes[p + 2] == b'\\'
                && bytes[p + 3] == b'x'
                && bytes[p + 4].is_ascii_hexdigit()
                && bytes[p + 5].is_ascii_hexdigit()
                && bytes[p + 6] == b'\''
            {
                let hi = (bytes[p + 4] as char).to_digit(16).unwrap_or(0);
                let lo = (bytes[p + 5] as char).to_digit(16).unwrap_or(0);
                let val = (hi << 4) | lo;
                p += 7;
                out.push(PreTok { kind: PreTokKind::Int, text: val.to_string(), span_start: start, span_end: p });
                continue;
            }
            if p + 4 < n && bytes[p + 2] == b'\\' && bytes[p + 4] == b'\'' {
                p += 5;
                out.push(PreTok {
                    kind: PreTokKind::Char,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
            if p + 3 < n && bytes[p + 2] != b'\'' && bytes[p + 2] != b'\\' && bytes[p + 3] == b'\'' {
                p += 4;
                out.push(PreTok {
                    kind: PreTokKind::Char,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
        }

        // Char literal (`'a'`, `'\n'`, `'\xHH'`, `'\u{...}'`, UTF-8) vs lifetime (`'a`, `'static`, `'_`)
        if c == b'\'' {
            let start = p;
            if p + 3 < n && bytes[p + 1] == b'\\' {
                if bytes[p + 3] == b'\'' {
                    p += 4;
                    out.push(PreTok {
                        kind: PreTokKind::Char,
                        text: src[start..p].to_string(),
                        span_start: start,
                        span_end: p,
                    });
                    continue;
                }
                if p + 5 < n
                    && bytes[p + 2] == b'x'
                    && bytes[p + 3].is_ascii_hexdigit()
                    && bytes[p + 4].is_ascii_hexdigit()
                    && bytes[p + 5] == b'\''
                {
                    p += 6;
                    out.push(PreTok {
                        kind: PreTokKind::Char,
                        text: src[start..p].to_string(),
                        span_start: start,
                        span_end: p,
                    });
                    continue;
                }
                if p + 6 < n && bytes[p + 2] == b'u' && bytes[p + 3] == b'{' {
                    let mut q = p + 4;
                    let mut digits = 0usize;
                    while q < n && digits < 6 && bytes[q].is_ascii_hexdigit() {
                        q += 1;
                        digits += 1;
                    }
                    if digits >= 1 && q + 1 < n && bytes[q] == b'}' && bytes[q + 1] == b'\'' {
                        p = q + 2;
                        out.push(PreTok {
                            kind: PreTokKind::Char,
                            text: src[start..p].to_string(),
                            span_start: start,
                            span_end: p,
                        });
                        continue;
                    }
                }
            }
            if p + 2 < n
                && bytes[p + 1] < 0x80
                && bytes[p + 1] != b'\''
                && bytes[p + 1] != b'\\'
                && bytes[p + 2] == b'\''
            {
                p += 3;
                out.push(PreTok {
                    kind: PreTokKind::Char,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
            if p + 2 < n && bytes[p + 1] >= 0x80 {
                let c1 = bytes[p + 1];
                let utf8_len = if (c1 & 0xE0) == 0xC0 {
                    2
                } else if (c1 & 0xF0) == 0xE0 {
                    3
                } else if (c1 & 0xF8) == 0xF0 {
                    4
                } else {
                    0
                };
                if utf8_len >= 2 && p + 1 + utf8_len < n && bytes[p + 1 + utf8_len] == b'\'' {
                    p += 2 + utf8_len;
                    out.push(PreTok {
                        kind: PreTokKind::Char,
                        text: src[start..p].to_string(),
                        span_start: start,
                        span_end: p,
                    });
                    continue;
                }
            }
            if p + 1 < n && is_ident_start_byte(bytes[p + 1]) {
                p += 2;
                while p < n && is_ident_cont_byte(bytes[p]) {
                    p += 1;
                }
                out.push(PreTok {
                    kind: PreTokKind::Lifetime,
                    text: src[start..p].to_string(),
                    span_start: start,
                    span_end: p,
                });
                continue;
            }
            out.push(PreTok { kind: PreTokKind::Punct, text: "'".to_string(), span_start: start, span_end: start + 1 });
            p += 1;
            continue;
        }

        // Identifier or keyword
        if is_ident_start_byte(c) {
            let start = p;
            p += 1;
            while p < n && is_ident_cont_byte(bytes[p]) {
                p += 1;
            }
            out.push(PreTok {
                kind: PreTokKind::Ident,
                text: src[start..p].to_string(),
                span_start: start,
                span_end: p,
            });
            continue;
        }

        // Integer or floating-point numeric literal
        if c.is_ascii_digit() {
            let start = p;
            let is_radix = c == b'0' && p + 1 < n && matches!(bytes[p + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O');
            if is_radix {
                p += 2;
                while p < n && is_ident_cont_byte(bytes[p]) {
                    p += 1;
                }
            } else {
                p += 1;
                while p < n && (bytes[p].is_ascii_digit() || bytes[p] == b'_') {
                    p += 1;
                }
                if p + 1 < n && bytes[p] == b'.' && bytes[p + 1].is_ascii_digit() {
                    p += 2;
                    while p < n && (bytes[p].is_ascii_digit() || bytes[p] == b'_') {
                        p += 1;
                    }
                }
                if p < n && (bytes[p] == b'e' || bytes[p] == b'E') {
                    let mut epos = p + 1;
                    if epos < n && (bytes[epos] == b'+' || bytes[epos] == b'-') {
                        epos += 1;
                    }
                    if epos < n && bytes[epos].is_ascii_digit() {
                        p = epos + 1;
                        while p < n && (bytes[p].is_ascii_digit() || bytes[p] == b'_') {
                            p += 1;
                        }
                    }
                }
                while p < n && is_ident_cont_byte(bytes[p]) {
                    p += 1;
                }
            }
            out.push(PreTok { kind: PreTokKind::Int, text: src[start..p].to_string(), span_start: start, span_end: p });
            continue;
        }

        // Delimiters
        let delim = match c {
            b'(' => Some(PreTokKind::LParen),
            b')' => Some(PreTokKind::RParen),
            b'{' => Some(PreTokKind::LBrace),
            b'}' => Some(PreTokKind::RBrace),
            b'[' => Some(PreTokKind::LBracket),
            b']' => Some(PreTokKind::RBracket),
            _ => None,
        };
        if let Some(kind) = delim {
            out.push(PreTok { kind, text: src[p..p + 1].to_string(), span_start: p, span_end: p + 1 });
            p += 1;
            continue;
        }

        // Multi-char and single-char punctuation
        let c1 = if p + 1 < n { bytes[p + 1] } else { 0 };
        let c2 = if p + 2 < n { bytes[p + 2] } else { 0 };
        let len = match c {
            b'.' if c1 == b'.' && c2 == b'=' => 3,
            b'<' if c1 == b'<' && c2 == b'=' => 3,
            b'>' if c1 == b'>' && c2 == b'=' => 3,
            b':' if c1 == b':' => 2,
            b'-' if c1 == b'>' || c1 == b'=' => 2,
            b'=' if c1 == b'=' || c1 == b'>' => 2,
            b'!' if c1 == b'=' => 2,
            b'<' if c1 == b'<' || c1 == b'=' => 2,
            b'>' if c1 == b'>' || c1 == b'=' => 2,
            b'&' if c1 == b'&' || c1 == b'=' => 2,
            b'|' if c1 == b'|' || c1 == b'=' => 2,
            b'.' if c1 == b'.' => 2,
            b'+' | b'*' | b'/' | b'%' | b'^' if c1 == b'=' => 2,
            _ => 1,
        };
        out.push(PreTok {
            kind: PreTokKind::Punct,
            text: src[p..p + len].to_string(),
            span_start: p,
            span_end: p + len,
        });
        p += len;
    }

    Ok(out)
}

/// Skip a balanced `(...)`, `[...]`, or `{...}` group starting at `start`, returning the index
/// immediately after the matching closing delimiter.
pub(crate) fn skip_balanced_group(tokens: &[PreTok], start: usize) -> usize {
    if start >= tokens.len() {
        return tokens.len();
    }
    let (open, close) = match tokens[start].kind {
        PreTokKind::LParen => (PreTokKind::LParen, PreTokKind::RParen),
        PreTokKind::LBracket => (PreTokKind::LBracket, PreTokKind::RBracket),
        PreTokKind::LBrace => (PreTokKind::LBrace, PreTokKind::RBrace),
        _ => return start + 1,
    };
    let mut depth = 1usize;
    let mut i = start + 1;
    while i < tokens.len() && depth > 0 {
        if tokens[i].kind == open {
            depth += 1;
        } else if tokens[i].kind == close {
            depth -= 1;
        }
        i += 1;
    }
    i
}

/// Strip outer `#[...]` and inner `#![...]` attributes cleanly from a token stream.
pub fn strip_attributes(tokens: &[PreTok]) -> Vec<PreTok> {
    let n = tokens.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if tokens[i].is_punct("#") {
            if i + 1 < n && tokens[i + 1].kind == PreTokKind::LBracket {
                i = skip_balanced_group(tokens, i + 1);
                continue;
            }
            if i + 2 < n && tokens[i + 1].is_punct("!") && tokens[i + 2].kind == PreTokKind::LBracket {
                i = skip_balanced_group(tokens, i + 2);
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out
}

/// Render preprocessing tokens back to clean, valid Rust source with guaranteed non-merging spacing.
pub fn render_tokens(tokens: &[PreTok]) -> String {
    let mut out = String::with_capacity(tokens.len() * 6);
    let mut angle_depth = 0usize;

    for (idx, tok) in tokens.iter().enumerate() {
        let prev = if idx > 0 { Some(&tokens[idx - 1]) } else { None };
        let prev2 = if idx > 1 { Some(&tokens[idx - 2]) } else { None };
        let opens_generic = tok.is_punct("<")
            && prev.is_some_and(|p| {
                p.is_punct("::")
                    || (p.kind == PreTokKind::Ident
                        && (p.text.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
                            || p.text == "impl"
                            || prev2.is_some_and(|p2| {
                                p2.kind == PreTokKind::Ident
                                    && matches!(p2.text.as_str(), "fn" | "struct" | "enum" | "type")
                            })))
            });
        let closes_generic = angle_depth > 0 && (tok.is_punct(">") || tok.is_punct(">>"));

        if let Some(p) = prev {
            let need_nl = p.is_punct(";") || p.kind == PreTokKind::RBrace;
            if need_nl && !tok.is_punct(";") && !tok.is_punct(",") && tok.kind != PreTokKind::RParen {
                out.push('\n');
            } else if opens_generic || closes_generic {
                if p.kind == PreTokKind::Punct
                    && tok.kind == PreTokKind::Punct
                    && puncts_could_merge(&p.text, &tok.text)
                {
                    out.push(' ');
                }
            } else if angle_depth > 0 && p.is_punct("<") {
                // Keep `<T` tight inside generic parameter/argument lists.
            } else if needs_space(p, tok) {
                out.push(' ');
            }
        }

        out.push_str(&tok.text);

        if opens_generic {
            angle_depth += 1;
        } else if angle_depth > 0 && tok.is_punct(">") {
            angle_depth -= 1;
        } else if angle_depth > 0 && tok.is_punct(">>") {
            angle_depth = angle_depth.saturating_sub(2);
        } else if angle_depth > 0
            && (tok.is_punct(";") || tok.kind == PreTokKind::LBrace || tok.kind == PreTokKind::RBrace)
        {
            angle_depth = 0;
        }
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn puncts_could_merge(prev: &str, cur: &str) -> bool {
    let Some(a) = prev.as_bytes().last().copied() else { return false };
    let Some(b) = cur.as_bytes().first().copied() else { return false };
    matches!(
        (a, b),
        (b':', b':')
            | (b'-', b'>')
            | (b'=', b'>')
            | (b'.', b'.')
            | (b'<', b'<')
            | (b'>', b'>')
            | (b'&', b'&')
            | (b'|', b'|')
            | (b'/', b'/')
            | (b'/', b'*')
            | (b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^' | b'!' | b'=' | b'<' | b'>', b'=')
    )
}

fn needs_space(prev: &PreTok, cur: &PreTok) -> bool {
    // Always separate two word-like tokens (including `b"..."` / `b'x'` prefixes after keywords).
    let prev_word = matches!(prev.kind, PreTokKind::Ident | PreTokKind::Int | PreTokKind::Lifetime);
    let cur_word = matches!(cur.kind, PreTokKind::Ident | PreTokKind::Int | PreTokKind::Lifetime)
        || (matches!(cur.kind, PreTokKind::String | PreTokKind::Char) && cur.text.starts_with('b'));
    if prev_word && cur_word {
        return true;
    }

    // Never merge two adjacent punctuators into a different operator/comment; otherwise keep tight around `::`.
    if prev.kind == PreTokKind::Punct && cur.kind == PreTokKind::Punct {
        if puncts_could_merge(&prev.text, &cur.text) {
            return true;
        }
        if prev.text == "::" || cur.text == "::" {
            return false;
        }
        return true;
    }

    // No space immediately inside parens/brackets or around `.` / `::`.
    if matches!(prev.kind, PreTokKind::LParen | PreTokKind::LBracket) {
        return false;
    }
    if matches!(cur.kind, PreTokKind::RParen | PreTokKind::RBracket) {
        return false;
    }
    if prev.is_punct(".") || cur.is_punct(".") || prev.is_punct("::") || cur.is_punct("::") {
        return false;
    }
    if cur.is_punct(",") || cur.is_punct(";") {
        return false;
    }
    // Keep `foo(` and `arr[` tight, but separate keywords like `if (x)` / `return [1]`.
    if prev.kind == PreTokKind::Ident
        && matches!(cur.kind, PreTokKind::LParen | PreTokKind::LBracket)
        && !matches!(prev.text.as_str(), "if" | "while" | "match" | "return" | "in" | "let" | "for")
    {
        return false;
    }
    if prev.is_punct("!") && matches!(cur.kind, PreTokKind::Ident | PreTokKind::LParen) {
        return false;
    }
    if prev.is_punct("&") && (cur_word || cur.kind == PreTokKind::LBracket) {
        return false;
    }
    if cur.is_punct(":") {
        return false;
    }
    // Default readable spacing everywhere else (`a + b`, `x: i64`, `fn f() { ... }`).
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Delim {
    Paren,
    Bracket,
    Brace,
}

impl Delim {
    pub(crate) fn from_open(k: PreTokKind) -> Option<Self> {
        match k {
            PreTokKind::LParen => Some(Self::Paren),
            PreTokKind::LBracket => Some(Self::Bracket),
            PreTokKind::LBrace => Some(Self::Brace),
            _ => None,
        }
    }

    pub(crate) fn open_tok(self) -> PreTok {
        match self {
            Self::Paren => PreTok::synth(PreTokKind::LParen, "("),
            Self::Bracket => PreTok::synth(PreTokKind::LBracket, "["),
            Self::Brace => PreTok::synth(PreTokKind::LBrace, "{"),
        }
    }

    pub(crate) fn close_tok(self) -> PreTok {
        match self {
            Self::Paren => PreTok::synth(PreTokKind::RParen, ")"),
            Self::Bracket => PreTok::synth(PreTokKind::RBracket, "]"),
            Self::Brace => PreTok::synth(PreTokKind::RBrace, "}"),
        }
    }
}

/// Split a token slice on depth-0 `,` (ignoring a single trailing comma).
pub(crate) fn split_top_level_commas(args: &[PreTok]) -> Vec<Vec<PreTok>> {
    let mut parts = Vec::new();
    let mut cur = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i].is_punct(",") {
            parts.push(std::mem::take(&mut cur));
            i += 1;
            continue;
        }
        if Delim::from_open(args[i].kind).is_some() {
            let end = skip_balanced_group(args, i);
            cur.extend_from_slice(&args[i..end]);
            i = end;
        } else {
            cur.push(args[i].clone());
            i += 1;
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// Find a depth-0 `;` in `args` (used to distinguish `vec![val; n]` from `vec![a, b, c]`).
pub(crate) fn find_top_level_semi(args: &[PreTok]) -> Option<usize> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i].is_punct(";") {
            return Some(i);
        }
        if Delim::from_open(args[i].kind).is_some() {
            i = skip_balanced_group(args, i);
        } else {
            i += 1;
        }
    }
    None
}

pub(crate) fn split_iter_call_args(toks: &[PreTok]) -> Vec<Vec<PreTok>> {
    let mut parts = Vec::new();
    let mut cur: Vec<PreTok> = Vec::new();
    let mut d = 0usize;
    let mut angle = 0usize;
    let mut in_pipes = false;
    for tok in toks {
        if Delim::from_open(tok.kind).is_some() {
            d += 1;
            cur.push(tok.clone());
        } else if matches!(tok.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
            cur.push(tok.clone());
        } else if d == 0 && tok.is_punct("<") && (angle > 0 || cur.last().is_some_and(|p| p.is_punct("::"))) {
            angle += 1;
            cur.push(tok.clone());
        } else if d == 0 && angle > 0 && tok.is_punct(">") {
            angle -= 1;
            cur.push(tok.clone());
        } else if d == 0 && angle > 0 && tok.is_punct(">>") {
            angle = angle.saturating_sub(2);
            cur.push(tok.clone());
        } else if d == 0 && angle == 0 && tok.is_punct("|") {
            if in_pipes {
                in_pipes = false;
            } else if cur.is_empty() || (cur.len() == 1 && cur[0].is_ident("move")) {
                in_pipes = true;
            }
            cur.push(tok.clone());
        } else if d == 0 && angle == 0 && !in_pipes && tok.is_punct(",") {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(tok.clone());
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// Parse a closure `|p0, p1| body` (or `move |...| body`) from a token slice.

/// Advance or decrement a balanced delimiter depth counter for a single token.
#[inline]
pub(crate) fn step_delim_depth(tok: &PreTok, depth: &mut usize) {
    if Delim::from_open(tok.kind).is_some() {
        *depth += 1;
    } else if matches!(tok.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
        *depth = depth.saturating_sub(1);
    }
}

/// Scan forward from `start` to the next depth-0 `;` (or `tokens.len()` if none).
pub(crate) fn find_stmt_end(tokens: &[PreTok], start: usize) -> usize {
    let mut i = start;
    let mut d = 0usize;
    while i < tokens.len() {
        if d == 0 && tokens[i].is_punct(";") {
            break;
        }
        step_delim_depth(&tokens[i], &mut d);
        i += 1;
    }
    i
}

/// Locate the depth-0 `:` type-annotation position and `=` initializer position inside a `let` statement.
pub(crate) fn find_let_colon_eq(stmt: &[PreTok]) -> (Option<usize>, Option<usize>) {
    let mut colon_pos = None;
    let mut eq_pos = None;
    let mut d = 0usize;
    for (idx, t) in stmt.iter().enumerate().skip(1) {
        if d == 0 {
            if t.is_punct(":") && colon_pos.is_none() {
                colon_pos = Some(idx);
            } else if t.is_punct("=") {
                eq_pos = Some(idx);
                break;
            }
        }
        step_delim_depth(t, &mut d);
    }
    (colon_pos, eq_pos)
}

/// Given `tokens[fn_idx]` == `fn`, locate `(param_inner_bounds, lbrace_idx, body_end_idx)`.
/// Returns `None` for body-less trait/extern declarations (`fn foo(...);`).
pub(crate) fn find_fn_body_and_params(
    tokens: &[PreTok],
    fn_idx: usize,
) -> Option<(Option<(usize, usize)>, usize, usize)> {
    let n = tokens.len();
    let mut p = fn_idx + 1;
    let mut d = 0usize;
    let mut param_bounds = None;
    while p < n {
        if d == 0 && tokens[p].kind == PreTokKind::LParen && param_bounds.is_none() {
            let rp_end = skip_balanced_group(tokens, p);
            param_bounds = Some((p + 1, rp_end - 1));
            p = rp_end;
            continue;
        }
        if d == 0 && (tokens[p].kind == PreTokKind::LBrace || tokens[p].is_punct(";")) {
            break;
        }
        step_delim_depth(&tokens[p], &mut d);
        p += 1;
    }
    if p < n && tokens[p].kind == PreTokKind::LBrace {
        let end = skip_balanced_group(tokens, p);
        Some((param_bounds, p, end))
    } else {
        None
    }
}
