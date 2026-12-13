//! The tokens a macro gets: expander tokens as rustc's token trees would have them (spacing from the source, a span
//! per token, `$crate`, invisible groups around interpolated fragments), and a derive's item as rustc hands it over:
//! configured (`#[cfg]`-false parts gone, `#[cfg_attr]` replaced by the attributes it gives) and without the
//! `#[derive]` attributes themselves.

use super::*;
use crate::arena::{NONE as NO_NODE, k};
use crate::driver::Expander;
use crate::tok::*;

/// A piece of a macro's input: a run of expander tokens, or one attribute `#[..]` around a token range (what a
/// `cfg_attr` gives).
#[derive(Clone, Copy)]
pub(crate) enum Piece {
    Run(usize, usize),
    Attr { pound: usize, content: (usize, usize) },
}

/// An edit of a macro's input: tokens `.0..1` replaced by attributes around the token ranges `.2`.
type Edit = (usize, usize, Vec<(usize, usize)>);

/// `kind` of a literal token as the bridge's `LitKind`.
fn lit_kind(k: u8) -> u8 {
    match k {
        kind::LIT_BYTE => 0,
        kind::LIT_CHAR => 1,
        kind::LIT_INT => 2,
        kind::LIT_FLOAT => 3,
        kind::LIT_STR => 4,
        kind::LIT_RAW_STR => 5,
        kind::LIT_BYTE_STR => 6,
        kind::LIT_RAW_BYTE_STR => 7,
        kind::LIT_C_STR => 8,
        _ => 9,
    }
}

impl Expander {
    /// The span of token `i`.
    pub(crate) fn pm_span(&self, i: usize) -> PmSpan {
        let (lo, ctx) = (self.toks.lo[i], self.toks.ctx[i]);
        // A token a proc macro made keeps the span it was given.
        if lo >= EXT_BASE
            && let Some(sp) = self.pm.as_ref().and_then(|p| p.ext_span(lo))
        {
            return PmSpan { ctx, ..sp };
        }
        let file = self.file_of_tok(i).map_or(NO_FILE, |f| f as u32);
        PmSpan { lo, hi: self.toks.hi[i], ctx, file }
    }

    /// Token `i` for the host (spacing filled in by the caller).
    fn pm_tok(&self, i: usize) -> PmTok {
        let t = &self.toks;
        let (kd, fl, aux) = (t.kind[i], t.flags[i], t.aux[i]);
        let span = self.pm_span(i);
        let text = || String::from_utf8_lossy(self.src.text(t.lo[i], t.hi[i])).into_owned();
        match kd {
            kind::IDENT => {
                let text = if aux == DOLLAR_CRATE { "$crate".to_string() } else { self.sym_text(aux) };
                PmTok { tag: tag::IDENT, text, raw: fl & F_RAW != 0, span, ..Default::default() }
            }
            kind::LIFETIME => {
                PmTok { tag: tag::LIFETIME, text: self.sym_text(aux), raw: fl & F_RAW != 0, span, ..Default::default() }
            }
            kind::PUNCT => {
                let text = char::from_u32(aux).map_or_else(String::new, |c| c.to_string());
                PmTok { tag: tag::OP, text, span, ..Default::default() }
            }
            kind::OPEN_PAREN | kind::OPEN_BRACKET | kind::OPEN_BRACE => {
                let d = match kd {
                    kind::OPEN_PAREN if fl & F_INVIS != 0 => delim::NONE,
                    kind::OPEN_PAREN => delim::PAREN,
                    kind::OPEN_BRACKET => delim::BRACKET,
                    _ => delim::BRACE,
                };
                PmTok { tag: tag::OPEN, kind: d, span, ..Default::default() }
            }
            kind::CLOSE_PAREN | kind::CLOSE_BRACKET | kind::CLOSE_BRACE => {
                PmTok { tag: tag::CLOSE, span, ..Default::default() }
            }
            kind::DOC => {
                let s = text();
                let block = fl & concorde_lex::TokenFlags::DOC_BLOCK != 0;
                let body = if block { s.get(3..s.len().saturating_sub(2)) } else { s.get(3..) };
                PmTok {
                    tag: tag::DOC,
                    text: body.unwrap_or("").to_string(),
                    raw: fl & concorde_lex::TokenFlags::DOC_INNER != 0,
                    block,
                    span,
                    ..Default::default()
                }
            }
            _ => {
                let s = text();
                let suffix = (aux != NO_SYM).then(|| self.sym_text(aux));
                let (lk, hashes, sym) = literal_parts(lit_kind(kd), &s, suffix.as_ref().map_or(0, |x| x.len()));
                PmTok { tag: tag::LIT, kind: lk, hashes, text: sym, suffix, span, ..Default::default() }
            }
        }
    }

    /// The tokens of `pieces` for the host, with rustc's spacing: `Alone` when whitespace (or a gap) follows a token in
    /// the source, else `Joint` before an operator and `JointHidden` before anything else.
    pub(crate) fn pm_tokens(&self, pieces: &[Piece]) -> Vec<PmTok> {
        let mut out: Vec<(PmTok, usize)> = vec![];
        for p in pieces {
            match *p {
                Piece::Run(lo, hi) => {
                    for i in lo..hi {
                        out.push((self.pm_tok(i), i));
                    }
                }
                Piece::Attr { pound, content: (lo, hi) } => {
                    // `#[content]`, with the `#`'s span (rustc gives the attribute it makes the `cfg_attr`'s).
                    let span = self.pm_span(pound);
                    let mut t =
                        PmTok { tag: tag::OP, text: "#".into(), spacing: spacing::JOINT, span, ..Default::default() };
                    out.push((t.clone(), usize::MAX));
                    t = PmTok {
                        tag: tag::OPEN,
                        kind: delim::BRACKET,
                        spacing: spacing::JOINT_HIDDEN,
                        span,
                        ..Default::default()
                    };
                    out.push((t, usize::MAX));
                    for i in lo..hi {
                        out.push((self.pm_tok(i), i));
                    }
                    out.push((PmTok { tag: tag::CLOSE, span, ..Default::default() }, usize::MAX));
                }
            }
        }
        for (t, i) in out.iter_mut() {
            if *i != usize::MAX {
                t.spacing = self.pm_spacing(*i);
            }
        }
        out.into_iter().map(|x| x.0).collect()
    }

    /// The spacing rustc's lexer gave token `i`, from the text after it where it was lexed (it stays with the token
    /// wherever a macro moves it): `Alone` before whitespace, a comment or the end, `Joint` before punctuation,
    /// `JointHidden` before anything else.
    fn pm_spacing(&self, i: usize) -> u8 {
        self.spacing_after(self.toks.lo[i], self.toks.hi[i])
    }

    /// The spacing of a token whose text is `lo..hi` in the sources, from the text after it (`pm_spacing`).
    pub(crate) fn spacing_after(&self, lo: u32, hi: u32) -> u8 {
        if lo >= hi {
            return spacing::ALONE;
        }
        let rest: &[u8] = if hi >= EXT_BASE {
            self.src.ext.get((hi - EXT_BASE) as usize..).unwrap_or(&[])
        } else {
            self.src.base.get(hi as usize..).unwrap_or(&[])
        };
        match rest.first() {
            None => spacing::ALONE,
            Some(c) if c.is_ascii_whitespace() => spacing::ALONE,
            Some(b'/') if matches!(rest.get(1), Some(b'/') | Some(b'*')) => spacing::ALONE,
            Some(c) if b"~!@#$%^&*-=+|;:,.<>/?".contains(c) => spacing::JOINT,
            Some(_) => spacing::JOINT_HIDDEN,
        }
    }

    /// The input of a derive on `item`: its tokens, configured, without its `#[derive]` attributes.
    pub(crate) fn pm_derive_input(&self, item: usize) -> Vec<PmTok> {
        let pieces = self.pm_configured(item, true, NO_NODE);
        self.pm_tokens(&pieces)
    }

    /// The tokens of `node` as pieces. `deep` (a derive's input, configured as rustc's `cfg_eval` does): dead subtrees
    /// left out (with the comma after one in a list), every `cfg_attr` replaced by the attributes it gives, and the
    /// `#[derive]` attributes of `node` left out. Else (an attribute macro's input) only `node`'s own `cfg_attr`s are
    /// replaced. The attribute node `drop_attr` is left out.
    pub(crate) fn pm_configured(&self, node: usize, deep: bool, drop_attr: u32) -> Vec<Piece> {
        let no_derive = deep;
        let a = &self.arena;
        let (lo, hi) = (a.tok_lo[node] as usize, a.tok_hi[node] as usize);
        // (first token, end token, replacement attributes) of each edit, in token order.
        let mut edits: Vec<Edit> = vec![];
        let end = a.end(node);
        let mut n = node;
        while n < end {
            let (tl, th) = (a.tok_lo[n] as usize, a.tok_hi[n] as usize);
            // An attribute macro's input: only the item's own attributes are looked at.
            if !deep && n != node && a.kind(n) != k::ATTR {
                n = a.end(n).max(n + 1);
                continue;
            }
            if self.dead[n] != 0 && n != node {
                let mut th = th;
                if th < hi && self.toks.kind[th] == kind::PUNCT && self.toks.aux[th] == b',' as u32 {
                    th += 1;
                }
                edits.push((tl, th, vec![]));
                n = a.end(n).max(n + 1);
                continue;
            }
            if a.kind(n) == k::ATTR && a.flags(n) & 1 == 0 {
                let (clo, chi) = self.attr_content(n);
                if n as u32 == drop_attr
                    || (no_derive && a.parent[n] as usize == node && {
                        let eff = self.attr_effective(n);
                        !eff.is_empty() && eff.iter().all(|&(x, y)| self.derive_head(x, y).is_some())
                    })
                {
                    edits.push((tl, th, vec![]));
                } else if clo < chi && self.toks.kind[clo] == kind::IDENT && self.toks.aux[clo] == self.names.cfg_attr {
                    edits.push((tl, th, self.attr_effective(n)));
                }
                n = a.end(n).max(n + 1);
                continue;
            }
            n += 1;
        }
        let mut pieces = vec![];
        let mut at = lo;
        for (tl, th, repl) in edits {
            if tl < at {
                continue;
            }
            if at < tl {
                pieces.push(Piece::Run(at, tl));
            }
            for c in repl {
                pieces.push(Piece::Attr { pound: tl, content: c });
            }
            at = th;
        }
        if at < hi {
            pieces.push(Piece::Run(at, hi));
        }
        pieces
    }
}

/// `(kind, hashes, symbol)` of a literal's text (`suffix_len`: the length of its suffix): the symbol is what is between
/// the quotes (and `#`s), or the number without its suffix.
pub fn literal_parts(kind: u8, text: &str, suffix_len: usize) -> (u8, u8, String) {
    let body = &text[..text.len().saturating_sub(suffix_len)];
    let quoted = |b: &str, q: char| -> String {
        let s = b.find(q).map_or(0, |i| i + 1);
        let e = b.rfind(q).unwrap_or(b.len()).max(s);
        b[s..e].to_string()
    };
    match kind {
        0 | 1 => (kind, 0, quoted(body, '\'')),
        4 | 6 | 8 => (kind, 0, quoted(body, '"')),
        5 | 7 | 9 => {
            let start = body.find(['#', '"']).unwrap_or(0);
            let hashes = body[start..].bytes().take_while(|&b| b == b'#').count();
            let inner = &body[start + hashes..body.len().saturating_sub(hashes)];
            (kind, hashes as u8, quoted(inner, '"'))
        }
        _ => (kind, 0, body.to_string()),
    }
}
