//! What the host asks the compiler while a macro runs: `TokenStream::from_str` and `Literal::from_str` (lexed with the
//! expander's lexer, exactly as source text), where a span is (`Span::line`, `column`, `file`, `source_text`,
//! `byte_range`), and whether a non-ASCII string is an identifier.

use super::*;
use crate::driver::Expander;
use crate::tok::*;
use concorde_lex::TokenFlags;

/// The expander answering the host.
pub(crate) struct Services<'a> {
    pub ex: &'a mut Expander,
}

/// `text`'s tokens as `PmTok`s (spans `span`), or the lexer's complaint.
fn lex_toks(ex: &mut Expander, text: &str, span: PmSpan) -> Result<Vec<PmTok>, String> {
    let b = text.as_bytes();
    let out = ex.lexer_for(b.len()).lex_blocking(b, &[0, b.len() as u32])?;
    let n = out.token_count();
    let (kd, fl, lo, hi, aux) = (out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let mut v = Vec::with_capacity(n);
    let mut depth = 0i32;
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
                depth += 1;
            }
            kind::CLOSE_PAREN | kind::CLOSE_BRACKET | kind::CLOSE_BRACE => {
                t.tag = tag::CLOSE;
                depth -= 1;
                if depth < 0 {
                    return Err(format!("unexpected closing delimiter: `{s}`"));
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
                let lk = match k {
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
                };
                let (lk, hashes, sym) = super::input::literal_parts(lk, s, suffix_len);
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
    if depth != 0 {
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
            let mut i = if hex || s.starts_with("0o") || s.starts_with("0b") { 2 } else { 0 };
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
        let before = &ex.src.base[start..lo];
        let line = 1 + before.iter().filter(|&&b| b == b'\n').count() as u32;
        let last = before.iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1);
        let col = 1 + String::from_utf8_lossy(&before[last..]).chars().count() as u32;
        PmSpanInfo {
            file: ex.display_path(&f.path),
            local: Some(f.path.to_string_lossy().into_owned()),
            line,
            col,
            byte_lo: s.lo.saturating_sub(f.start),
            byte_hi: s.hi.saturating_sub(f.start),
            text: span_text(ex, s),
        }
    }

    fn ident(&mut self, text: &str) -> Option<String> {
        let v = lex_toks(self.ex, text, PmSpan::default()).ok()?;
        (v.len() == 1 && v[0].tag == tag::IDENT && !v[0].raw).then(|| text.to_string())
    }
}
