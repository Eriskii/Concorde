//! The tokens a macro gets: expander tokens as rustc's token trees would have them (spacing from the source, a span
//! per token, `$crate`, invisible groups around interpolated fragments), and a derive's item as rustc hands it over:
//! configured (`#[cfg]`-false parts gone, `#[cfg_attr]` replaced by the attributes it gives) and without the
//! `#[derive]` attributes themselves.

use super::*;
use crate::arena::k;
use crate::driver::Expander;
use crate::tok::*;

/// A piece of a macro's input: a run of expander tokens, or one attribute `#[..]` around a token range (what a
/// `cfg_attr` gives).
#[derive(Clone, Copy)]
pub(crate) enum Piece {
    Run(usize, usize),
    Attr { pound: usize, content: (usize, usize) },
}

/// `kind` of a literal token as the bridge's `LitKind`.
pub(super) fn lit_kind(k: u8) -> u8 {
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

    /// The span of token `i` in `t` using a 1-entry `(file_idx, start, end)` cache and a 1-entry
    /// `(ext_lo, ext_hi, ext_sp)` cache to avoid repeating binary searches on consecutive tokens.
    #[inline]
    fn pm_span_cached_in(
        &self,
        t: &Toks,
        i: usize,
        file_cache: &mut (u32, u32, u32),
        ext_cache: &mut (u32, u32, Option<PmSpan>),
    ) -> PmSpan {
        let (lo, ctx) = (t.lo[i], t.ctx[i]);
        // A token a proc macro made keeps the span it was given.
        if lo >= EXT_BASE {
            let sp = if lo >= ext_cache.0 && lo < ext_cache.1 {
                ext_cache.2
            } else if let Some(pm) = self.pm.as_ref() {
                let idx = pm.ext_pos.partition_point(|e| e.0 <= lo).checked_sub(1);
                if let Some((a, b, sp)) = idx.map(|k| pm.ext_pos[k])
                    && a <= lo
                    && lo < b.max(a + 1)
                {
                    *ext_cache = (a, b.max(a + 1), Some(sp));
                    Some(sp)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(sp) = sp {
                return PmSpan { ctx, ..sp };
            }
            return PmSpan { lo, hi: t.hi[i], ctx, file: NO_FILE };
        }
        let file = if lo >= file_cache.1 && lo < file_cache.2 {
            file_cache.0
        } else if self.files.is_empty() {
            NO_FILE
        } else {
            let idx = self.files.partition_point(|f| f.start <= lo).max(1) - 1;
            let start = if idx == 0 { 0 } else { self.files[idx].start };
            let end = self.files.get(idx + 1).map_or(EXT_BASE, |f| f.start);
            *file_cache = (idx as u32, start, end);
            idx as u32
        };
        PmSpan { lo, hi: t.hi[i], ctx, file }
    }

    /// Token `i` of `t` for the host, with its spacing and cached file/ext span computed in one pass.
    fn pm_tok_in(
        &self,
        t: &Toks,
        i: usize,
        file_cache: &mut (u32, u32, u32),
        ext_cache: &mut (u32, u32, Option<PmSpan>),
    ) -> PmTok {
        let (kd, fl, aux) = (t.kind[i], t.flags[i], t.aux[i]);
        let (tlo, thi) = (t.lo[i], t.hi[i]);
        let span = self.pm_span_cached_in(t, i, file_cache, ext_cache);
        let spacing = self.spacing_after(tlo, thi);
        match kd {
            kind::IDENT => {
                let text = if aux == DOLLAR_CRATE { "$crate".to_owned() } else { self.sym_text(aux) };
                PmTok { tag: tag::IDENT, text, raw: fl & F_RAW != 0, spacing, span, ..Default::default() }
            }
            kind::LIFETIME => {
                PmTok { tag: tag::LIFETIME, text: self.sym_text(aux), raw: fl & F_RAW != 0, spacing, span, ..Default::default() }
            }
            kind::PUNCT => {
                let text = char::from_u32(aux).map_or_else(String::new, String::from);
                PmTok { tag: tag::OP, text, spacing, span, ..Default::default() }
            }
            kind::OPEN_PAREN | kind::OPEN_BRACKET | kind::OPEN_BRACE => {
                let d = match kd {
                    kind::OPEN_PAREN if fl & F_INVIS != 0 => delim::NONE,
                    kind::OPEN_PAREN => delim::PAREN,
                    kind::OPEN_BRACKET => delim::BRACKET,
                    _ => delim::BRACE,
                };
                PmTok { tag: tag::OPEN, kind: d, spacing, span, ..Default::default() }
            }
            kind::CLOSE_PAREN | kind::CLOSE_BRACKET | kind::CLOSE_BRACE => {
                PmTok { tag: tag::CLOSE, spacing, span, ..Default::default() }
            }
            kind::DOC => {
                let bytes = self.src.text(tlo, thi);
                let block = fl & concorde_lex::TokenFlags::DOC_BLOCK != 0;
                let mut text = match std::str::from_utf8(bytes) {
                    Ok(s) => {
                        let body = if block { s.get(3..s.len().saturating_sub(2)) } else { s.get(3..) };
                        body.unwrap_or("").to_owned()
                    }
                    Err(_) => {
                        let s = String::from_utf8_lossy(bytes);
                        let body = if block { s.get(3..s.len().saturating_sub(2)) } else { s.get(3..) };
                        body.unwrap_or("").to_owned()
                    }
                };
                if text.as_bytes().contains(&b'\r') {
                    if block {
                        text = text.replace("\r\n", "\n");
                    } else if text.ends_with('\r') {
                        text.pop();
                    }
                }
                PmTok {
                    tag: tag::DOC,
                    text,
                    raw: fl & concorde_lex::TokenFlags::DOC_INNER != 0,
                    block,
                    spacing,
                    span,
                    ..Default::default()
                }
            }
            _ => {
                let bytes = self.src.text(tlo, thi);
                let suffix = (aux != NO_SYM).then(|| self.sym_text(aux));
                let slen = suffix.as_ref().map_or(0, String::len);
                let (lk, hashes, sym) = match std::str::from_utf8(bytes) {
                    Ok(s) => literal_parts(lit_kind(kd), s, slen),
                    Err(_) => literal_parts(lit_kind(kd), &String::from_utf8_lossy(bytes), slen),
                };
                PmTok { tag: tag::LIT, kind: lk, hashes, text: sym, suffix, spacing, span, ..Default::default() }
            }
        }
    }

    /// The tokens of `pieces` for the host, with rustc's spacing: `Alone` when whitespace (or a gap) follows a token in
    /// the source, else `Joint` before an operator and `JointHidden` before anything else.
    pub(crate) fn pm_tokens(&self, pieces: &[Piece]) -> Vec<PmTok> {
        let cap: usize = pieces
            .iter()
            .map(|p| {
                let (lo, hi, extra) = match *p {
                    Piece::Run(lo, hi) => (lo, hi, 0),
                    Piece::Attr { content: (lo, hi), .. } => (lo, hi, 3),
                };
                let groups = self.toks.flags[lo..hi].iter().filter(|&&f| f & F_EXPR_OPEN != 0).count();
                hi.saturating_sub(lo) + extra + 2 * groups
            })
            .sum();
        let mut out = Vec::with_capacity(cap);
        let mut file_cache = (NO_FILE, u32::MAX, 0u32);
        let mut ext_cache: (u32, u32, Option<PmSpan>) = (u32::MAX, 0, None);
        let push_toks = |out: &mut Vec<PmTok>,
                         t: &Toks,
                         lo: usize,
                         hi: usize,
                         file_cache: &mut (u32, u32, u32),
                         ext_cache: &mut (u32, u32, Option<PmSpan>)| {
            for i in lo..hi {
                let tok = self.pm_tok_in(t, i, file_cache, ext_cache);
                let span = tok.span;
                let flags = if tok.tag == tag::DOC { 0 } else { t.flags[i] };
                if flags & F_EXPR_OPEN != 0 {
                    out.push(PmTok { tag: tag::OPEN, kind: delim::NONE, span, ..Default::default() });
                }
                out.push(tok);
                if flags & F_EXPR_CLOSE != 0 {
                    out.push(PmTok { tag: tag::CLOSE, span, ..Default::default() });
                }
            }
        };
        let append = |out: &mut Vec<PmTok>,
                      lo: usize,
                      hi: usize,
                      file_cache: &mut (u32, u32, u32),
                      ext_cache: &mut (u32, u32, Option<PmSpan>)| {
            let mut d_idx = self.deferred.partition_point(|d| (d.tok as usize) < lo);
            if d_idx >= self.deferred.len() || (self.deferred[d_idx].tok as usize) >= hi {
                push_toks(out, &self.toks, lo, hi, file_cache, ext_cache);
                return;
            }
            let mut i = lo;
            while i < hi {
                if d_idx < self.deferred.len() && (self.deferred[d_idx].tok as usize) == i {
                    let dr = self.deferred[d_idx];
                    let skip = dr.tokens() as usize;
                    d_idx += 1;
                    if i + skip <= hi && self.emit_deferred_pm_tokens(d_idx - 1, out, file_cache, ext_cache) {
                        i += skip;
                        continue;
                    }
                }
                push_toks(out, &self.toks, i, i + 1, file_cache, ext_cache);
                i += 1;
            }
        };
        for p in pieces {
            match *p {
                Piece::Run(lo, hi) => append(&mut out, lo, hi, &mut file_cache, &mut ext_cache),
                Piece::Attr { pound, content: (lo, hi) } => {
                    // `#[content]`, with the `#`'s span (rustc gives the attribute it makes the `cfg_attr`'s).
                    let span = self.pm_span_cached_in(&self.toks, pound, &mut file_cache, &mut ext_cache);
                    out.push(PmTok {
                        tag: tag::OP,
                        text: "#".to_owned(),
                        spacing: spacing::JOINT,
                        span,
                        ..Default::default()
                    });
                    out.push(PmTok {
                        tag: tag::OPEN,
                        kind: delim::BRACKET,
                        spacing: spacing::JOINT_HIDDEN,
                        span,
                        ..Default::default()
                    });
                    append(&mut out, lo, hi, &mut file_cache, &mut ext_cache);
                    out.push(PmTok { tag: tag::CLOSE, span, ..Default::default() });
                }
            }
        }
        out
    }

    /// Read-only materialization of deferred body `d` directly into `out` when a proc macro (`#[async_trait]`,
    /// `#[tracing::instrument]`, etc.) inspects an item emitted by `macro_rules!` or `#[derive]` whose fn body was
    /// deferred (`DeferKind::{Rules, Derive}`).
    fn emit_deferred_pm_tokens(
        &self,
        d: usize,
        out: &mut Vec<PmTok>,
        file_cache: &mut (u32, u32, u32),
        ext_cache: &mut (u32, u32, Option<PmSpan>),
    ) -> bool {
        let emit_range = |out: &mut Vec<PmTok>,
                          t: &Toks,
                          lo: usize,
                          hi: usize,
                          file_cache: &mut (u32, u32, u32),
                          ext_cache: &mut (u32, u32, Option<PmSpan>)| {
            for i in lo..hi {
                let tok = self.pm_tok_in(t, i, file_cache, ext_cache);
                let span = tok.span;
                let flags = if tok.tag == tag::DOC { 0 } else { t.flags[i] };
                if flags & F_EXPR_OPEN != 0 {
                    out.push(PmTok { tag: tag::OPEN, kind: delim::NONE, span, ..Default::default() });
                }
                out.push(tok);
                if flags & F_EXPR_CLOSE != 0 {
                    out.push(PmTok { tag: tag::CLOSE, span, ..Default::default() });
                }
            }
        };
        if let Some(&(mlo, mhi)) = self.materialized.get(&(d as u32)) {
            emit_range(out, &self.toks, mlo as usize, mhi as usize, file_cache, ext_cache);
            return true;
        }
        let dr = self.deferred[d];
        let e = self.expansions[dr.exp as usize];
        match dr.kind {
            crate::driver::DeferKind::Rules { pc, n, depth, stack } => {
                let rec = crate::plan::DeferRec { out_off: 0, pc, n, depth, stack: 0 };
                let st = &self.defer_stack[stack as usize..(stack + 2 * depth) as usize];
                let mut local = Toks::default();
                let res = crate::expand::with_worker_scratch(|scr| {
                    crate::expand::expand_region_into_local(
                        &self.prog,
                        e.arm,
                        &self.toks,
                        &self.src,
                        (e.args.0 as usize, e.args.1 as usize),
                        e.ctx_base,
                        scr,
                        &rec,
                        st,
                        &mut local,
                    )
                });
                if res.is_ok() {
                    emit_range(out, &local, 0, local.len(), file_cache, ext_cache);
                    true
                } else {
                    false
                }
            }
            crate::driver::DeferKind::Derive { item, list_idx } => {
                let Ok((text, crate_marker)) = self.derive_body_text(item, list_idx) else {
                    return false;
                };
                let span = self.pm_span_cached_in(&self.toks, dr.tok as usize, file_cache, ext_cache);
                if let Some(Ok(mut toks)) = super::services::lex_toks_ascii_fast(&text, span) {
                    if !crate_marker.is_empty() {
                        for t in &mut toks {
                            if t.tag == tag::IDENT && t.text == crate_marker.as_ref() {
                                "$crate".clone_into(&mut t.text);
                            }
                        }
                    }
                    out.extend(toks);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// The spacing of a token whose text is `lo..hi` in the sources, from the text after it: `Alone` before
    /// whitespace, a comment or the end, `Joint` before punctuation, `JointHidden` before anything else.
    #[inline]
    pub(crate) fn spacing_after(&self, lo: u32, hi: u32) -> u8 {
        spacing_after_src(&self.src, lo, hi)
    }

    /// The tokens of `node` as pieces. `deep` (a derive's input, configured as rustc's `cfg_eval` does): dead subtrees
    /// left out (with the comma after one in a list), every `cfg_attr` replaced by the attributes it gives, and the
    /// `#[derive]` attributes of `node` left out. Else (an attribute macro's input) only `node`'s own `cfg_attr`s are
    /// replaced. The attribute node `drop_attr` is left out.
    pub(crate) fn pm_configured(&self, node: usize, deep: bool, drop_attr: u32) -> Vec<Piece> {
        let no_derive = deep;
        let a = &self.arena;
        let (lo, hi) = (a.tok_lo[node] as usize, a.tok_hi[node] as usize);
        let mut pieces: Vec<Piece> = Vec::with_capacity(4);
        let mut at = lo;
        let emit_edit = |pieces: &mut Vec<Piece>, at: &mut usize, tl: usize, th: usize, repl: &[(usize, usize)]| {
            if tl < *at {
                return;
            }
            if *at < tl {
                pieces.push(Piece::Run(*at, tl));
            }
            for &c in repl {
                pieces.push(Piece::Attr { pound: tl, content: c });
            }
            *at = th;
        };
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
                emit_edit(&mut pieces, &mut at, tl, th, &[]);
                n = a.end(n).max(n + 1);
                continue;
            }
            if a.kind(n) == k::ATTR && a.flags(n) & 1 == 0 {
                let (clo, chi) = self.attr_content(n);
                let is_cfg_attr =
                    clo < chi && self.toks.kind[clo] == kind::IDENT && self.toks.aux[clo] == self.names.cfg_attr;
                if n as u32 == drop_attr
                    || (no_derive && a.parent[n] as usize == node && !is_cfg_attr && self.derive_head(clo, chi).is_some())
                {
                    emit_edit(&mut pieces, &mut at, tl, th, &[]);
                } else if is_cfg_attr {
                    let eff = self.attr_effective(n);
                    if no_derive
                        && a.parent[n] as usize == node
                        && !eff.is_empty()
                        && eff.iter().all(|&(x, y)| self.derive_head(x, y).is_some())
                    {
                        emit_edit(&mut pieces, &mut at, tl, th, &[]);
                    } else {
                        emit_edit(&mut pieces, &mut at, tl, th, &eff);
                    }
                }
                n = a.end(n).max(n + 1);
                continue;
            }
            n += 1;
        }
        if at < hi {
            pieces.push(Piece::Run(at, hi));
        }
        pieces
    }
}

/// The spacing of a token whose text is `lo..hi` in `src`, from the text after it: `Alone` before whitespace, a
/// comment or the end, `Joint` before punctuation, `JointHidden` before anything else.
#[inline]
pub(super) fn spacing_after_src(src: &Source, lo: u32, hi: u32) -> u8 {
    const SLASH: u8 = 3;
    const LUT: [u8; 256] = {
        let mut t = [spacing::JOINT_HIDDEN; 256];
        t[b' ' as usize] = spacing::ALONE;
        t[b'\t' as usize] = spacing::ALONE;
        t[b'\n' as usize] = spacing::ALONE;
        t[b'\x0C' as usize] = spacing::ALONE;
        t[b'\r' as usize] = spacing::ALONE;
        let punct = b"~!@#$%^&*-=+|;:,.<>?";
        let mut i = 0;
        while i < punct.len() {
            t[punct[i] as usize] = spacing::JOINT;
            i += 1;
        }
        t[b'/' as usize] = SLASH;
        t
    };
    if lo >= hi {
        return spacing::ALONE;
    }
    let (c, next_b) = if hi >= EXT_BASE {
        let idx = (hi - EXT_BASE) as usize;
        let Some(&c) = src.ext.get(idx) else {
            return spacing::ALONE;
        };
        (c, src.ext.get(idx + 1).copied())
    } else {
        let idx = hi as usize;
        let Some(&c) = src.base.get(idx) else {
            return spacing::ALONE;
        };
        (c, src.base.get(idx + 1).copied())
    };
    let cls = LUT[c as usize];
    if cls != SLASH {
        cls
    } else if matches!(next_b, Some(b'/') | Some(b'*')) {
        spacing::ALONE
    } else {
        spacing::JOINT
    }
}

/// `(kind, hashes, symbol)` of a literal's text (`suffix_len`: the length of its suffix): the symbol is what is between
/// the quotes (and `#`s), or the number without its suffix. Normalizes `\r\n` line endings inside string/byte/c-string
/// literals to `\n` (matching rustc's source-file normalization before proc-macro tokenization).
pub fn literal_parts(kind: u8, text: &str, suffix_len: usize) -> (u8, u8, String) {
    let body = &text[..text.len().saturating_sub(suffix_len)];
    let quoted = |b: &str, q: char| -> String {
        let s = b.find(q).map_or(0, |i| i + 1);
        let e = b.rfind(q).unwrap_or(b.len()).max(s);
        let inner = &b[s..e];
        if inner.as_bytes().contains(&b'\r') {
            inner.replace("\r\n", "\n")
        } else {
            inner.to_string()
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use crate::driver::{ExpandInput, Expander};
    use crate::tok::{Source, Symbols, Toks};

    #[test]
    fn pm_tokens_restores_delimiter_none_for_elided_expr_groups_and_skips_doc() {
        let mut src = Source::new(b"a::b /// doc\n".to_vec());
        let mut syms = Symbols::new(vec![], vec![]);
        let sym_a = syms.intern(&mut src, b"a");
        let sym_b = syms.intern(&mut src, b"b");
        let mut toks = Toks::default();
        // Token 0..=3: `a::b` marked with elided expr bounds (`F_EXPR_OPEN` on `a`, `F_EXPR_CLOSE` on `b`).
        toks.push(kind::IDENT, F_EXPR_OPEN, 0, 1, sym_a, 0);
        toks.push(kind::PUNCT, F_JOINT, 1, 2, b':' as u32, 0);
        toks.push(kind::PUNCT, 0, 2, 3, b':' as u32, 0);
        toks.push(kind::IDENT, F_EXPR_CLOSE | F_ALONE, 3, 4, sym_b, 0);
        // Token 4: block doc comment with `DOC_BLOCK` (bit 3, same bit as `F_EXPR_CLOSE`) must NOT emit a stray CLOSE.
        toks.push(kind::DOC, concorde_lex::TokenFlags::DOC_BLOCK, 5, 12, 0, 0);
        let ex = Expander::new(ExpandInput { toks, src, syms, arena: Arena::default(), crates: vec![] });
        let out = ex.pm_tokens(&[Piece::Run(0, 5)]);
        assert_eq!(out[0].tag, tag::OPEN);
        assert_eq!(out[0].kind, delim::NONE);
        assert_eq!(out[1].text, "a");
        assert_eq!(out[4].text, "b");
        assert_eq!(out[5].tag, tag::CLOSE);
        assert_eq!(out[6].tag, tag::DOC);
        assert_eq!(out.len(), 7, "DOC_BLOCK on DOC token must not emit a stray Delimiter::None CLOSE");
    }

    #[test]
    fn pm_tokens_normalizes_crlf_in_string_literals_and_doc_comments() {
        // String literal with CRLF line endings (matching `indoc` `test_formatdoc::carriage_return`) + escaped `\r`.
        let (lk, h, s) = literal_parts(4, "\"\r\n        {}\r\n\r\n            \\\\{}\r\n        {}\\r\"", 0);
        assert_eq!((lk, h), (4, 0));
        assert_eq!(s, "\n        {}\n\n            \\\\{}\n        {}\\r");

        // Raw string and raw byte string literals also normalize CRLF -> LF.
        let (lk, h, rs) = literal_parts(5, "r#\"a\r\nb\r\n\"#", 0);
        assert_eq!((lk, h, rs.as_str()), (5, 1, "a\nb\n"));
        let (lk, h, bs) = literal_parts(6, "b\"x\r\ny\"", 0);
        assert_eq!((lk, h, bs.as_str()), (6, 0, "x\ny"));

        // Line and block doc comments strip CRLF.
        let bytes = b"/// line doc\r\n/** a\r\nb */".to_vec();
        let src = Source::new(bytes);
        let syms = Symbols::new(vec![], vec![]);
        let mut toks = Toks::default();
        toks.push(kind::DOC, 0, 0, 13, 0, 0); // `/// line doc\r`
        toks.push(kind::DOC, concorde_lex::TokenFlags::DOC_BLOCK, 14, 25, 0, 0); // `/** a\r\nb */`
        let ex = Expander::new(ExpandInput { toks, src, syms, arena: Arena::default(), crates: vec![] });
        let out = ex.pm_tokens(&[Piece::Run(0, 2)]);
        assert_eq!(out[0].text, " line doc");
        assert_eq!(out[1].text, " a\nb ");
    }
}
