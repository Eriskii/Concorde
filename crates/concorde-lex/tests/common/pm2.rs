//! `proc-macro2` (its fallback lexer, outside a proc macro) as an oracle. Its token trees are flattened back into
//! a token list: groups become open/close tokens, `'a` becomes one lifetime, and a doc comment's
//! `#[doc = "..."]` expansion becomes one doc comment token.

use concorde_lex::{TokenFlags, TokenKind};
use proc_macro2::{Delimiter, Literal, Spacing, TokenStream, TokenTree};

use super::canon::{CTok, set_joint_rule};

enum Raw {
    Ident(String),
    Punct(char, bool),
    Lit(Literal),
    Open(Delimiter),
    Close(Delimiter),
}

struct RawTok {
    raw: Raw,
    lo: usize,
    hi: usize,
}

/// Why `proc-macro2` produced no tokens for a file.
pub struct Rejected(pub String);

/// An oracle token plus what `proc-macro2` itself said about spacing.
pub struct PmTok {
    pub tok: CTok,
    /// `proc-macro2`'s own `Spacing::Joint`, for puncts.
    pub pm_joint: bool,
}

fn flatten(stream: TokenStream, out: &mut Vec<RawTok>) {
    for tt in stream {
        match tt {
            TokenTree::Group(g) => {
                let o = g.span_open().byte_range();
                out.push(RawTok { raw: Raw::Open(g.delimiter()), lo: o.start, hi: o.end });
                flatten(g.stream(), out);
                let c = g.span_close().byte_range();
                out.push(RawTok { raw: Raw::Close(g.delimiter()), lo: c.start, hi: c.end });
            }
            TokenTree::Ident(i) => {
                let r = i.span().byte_range();
                out.push(RawTok { raw: Raw::Ident(i.to_string()), lo: r.start, hi: r.end });
            }
            TokenTree::Punct(p) => {
                let r = p.span().byte_range();
                let raw = Raw::Punct(p.as_char(), p.spacing() == Spacing::Joint);
                out.push(RawTok { raw, lo: r.start, hi: r.end });
            }
            TokenTree::Literal(l) => {
                let r = l.span().byte_range();
                out.push(RawTok { lo: r.start, hi: r.end, raw: Raw::Lit(l) });
            }
        }
    }
}

/// Byte offset of (1-based line, 0-based char column).
fn offset_of(src: &str, line: usize, column: usize) -> usize {
    let mut start = 0;
    for _ in 1..line {
        start += src[start..].find('\n').map_or(src.len() - start, |i| i + 1);
    }
    start + src[start..].char_indices().nth(column).map_or(src.len() - start, |(i, _)| i)
}

pub fn tokens(src: &str) -> Result<Vec<PmTok>, Rejected> {
    let stream: TokenStream = src.parse().map_err(|e| Rejected(format!("{e}")))?;
    let mut raw = Vec::new();
    let first_span = stream.clone().into_iter().next().map(|t| t.span());
    flatten(stream, &mut raw);
    let Some(first_span) = first_span else { return Ok(Vec::new()) };
    // `byte_range` is global across everything parsed on this thread; calibrate with the first token's line/column.
    let start = first_span.start();
    let first_local = offset_of(src, start.line, start.column);
    let base = first_span.byte_range().start - first_local;
    for r in &mut raw {
        r.lo -= base;
        r.hi -= base;
    }
    Ok(merge(src, raw))
}

fn merge(src: &str, raw: Vec<RawTok>) -> Vec<PmTok> {
    let mut out: Vec<PmTok> = Vec::with_capacity(raw.len());
    let mut i = 0;
    let delim = |d: Delimiter, open: bool| match (d, open) {
        (Delimiter::Parenthesis, true) => TokenKind::OpenParen,
        (Delimiter::Parenthesis, false) => TokenKind::CloseParen,
        (Delimiter::Bracket, true) => TokenKind::OpenBracket,
        (Delimiter::Bracket, false) => TokenKind::CloseBracket,
        (_, true) => TokenKind::OpenBrace,
        (_, false) => TokenKind::CloseBrace,
    };
    while i < raw.len() {
        let t = &raw[i];
        let mut c = CTok::new(TokenKind::Punct, t.lo, t.hi);
        let mut pm_joint = false;
        let mut used = 1;
        match &t.raw {
            Raw::Open(d) => c.kind = delim(*d, true),
            Raw::Close(d) => c.kind = delim(*d, false),
            Raw::Ident(s) => {
                c.kind = TokenKind::Ident;
                match s.strip_prefix("r#") {
                    Some(name) => {
                        c.flags |= TokenFlags::RAW;
                        c.name = Some(name.to_string());
                    }
                    None => c.name = Some(s.clone()),
                }
            }
            Raw::Lit(l) => {
                let (kind, suffix) = super::lit::classify(l, &src[t.lo..t.hi]);
                c.kind = kind;
                c.name = suffix;
            }
            Raw::Punct('\'', _) if matches!(raw.get(i + 1), Some(RawTok { raw: Raw::Ident(_), lo, .. }) if *lo == t.hi) =>
            {
                let n = &raw[i + 1];
                c.kind = TokenKind::Lifetime;
                c.hi = n.hi;
                let Raw::Ident(name) = &n.raw else { unreachable!() };
                match name.strip_prefix("r#") {
                    Some(rest) => {
                        c.flags |= TokenFlags::RAW;
                        c.name = Some(rest.to_string());
                    }
                    None => c.name = Some(name.clone()),
                }
                used = 2;
            }
            Raw::Punct('#', _) if t.hi - t.lo >= 3 => {
                // Doc comment: `#` [`!`] `[` `doc` `=` literal `]`, all spanning the comment.
                let inner = matches!(raw.get(i + 1), Some(RawTok { raw: Raw::Punct('!', _), .. }));
                let lit_at = i + if inner { 5 } else { 4 };
                let Some(RawTok { raw: Raw::Lit(lit), .. }) = raw.get(lit_at) else {
                    panic!("malformed doc expansion")
                };
                c.kind = TokenKind::DocComment;
                let text = &src[t.lo..t.hi];
                let block = text.starts_with("/*");
                if inner {
                    c.flags |= TokenFlags::DOC_INNER;
                }
                if block {
                    c.flags |= TokenFlags::DOC_BLOCK;
                }
                // Stash the literal so the comparison can check the comment's text.
                c.name = Some(lit.to_string());
                used = lit_at + 2 - i;
            }
            Raw::Punct(ch, j) => {
                c.punct = *ch as u8;
                pm_joint = *j;
            }
        }
        out.push(PmTok { tok: c, pm_joint });
        i += used;
    }
    let mut toks: Vec<CTok> = out.iter().map(|p| p.tok.clone()).collect();
    set_joint_rule(&mut toks);
    for (p, t) in out.iter_mut().zip(toks) {
        p.tok.joint = t.joint;
    }
    out
}

/// The literal `proc-macro2` expects for a doc comment token whose source text is `text`.
pub fn doc_literal(text: &str, block: bool) -> String {
    let content = if block { &text[3..text.len() - 2] } else { &text[3..] };
    Literal::string(content).to_string()
}
