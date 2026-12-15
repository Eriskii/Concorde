//! A macro's output tokens appended to the expander's: operators split into one-character punctuation (joint within
//! an operator, and after it when the macro made it joint before another operator), an invisible group as the
//! expander's invisible parentheses, a negative number as `-` and the number, and each token's text at its span when
//! the span's source text is that text (else new text), with the span's syntax context.

use super::*;
use crate::driver::Expander;
use crate::tok::*;

/// Writes the text of a literal (rustc's `literal_to_string`) into `out` without intermediate allocations.
fn write_lit_text(out: &mut String, kind: u8, hashes: u8, sym: &str, suffix: Option<&str>) {
    let push_hashes = |s: &mut String, n: u8| {
        for _ in 0..n {
            s.push('#');
        }
    };
    match kind {
        0 => {
            out.push_str("b'");
            out.push_str(sym);
            out.push('\'');
        }
        1 => {
            out.push('\'');
            out.push_str(sym);
            out.push('\'');
        }
        4 => {
            out.push('"');
            out.push_str(sym);
            out.push('"');
        }
        5 => {
            out.push('r');
            push_hashes(out, hashes);
            out.push('"');
            out.push_str(sym);
            out.push('"');
            push_hashes(out, hashes);
        }
        6 => {
            out.push_str("b\"");
            out.push_str(sym);
            out.push('"');
        }
        7 => {
            out.push_str("br");
            push_hashes(out, hashes);
            out.push('"');
            out.push_str(sym);
            out.push('"');
            push_hashes(out, hashes);
        }
        8 => {
            out.push_str("c\"");
            out.push_str(sym);
            out.push('"');
        }
        9 => {
            out.push_str("cr");
            push_hashes(out, hashes);
            out.push('"');
            out.push_str(sym);
            out.push('"');
            push_hashes(out, hashes);
        }
        _ => out.push_str(sym),
    }
    if let Some(x) = suffix {
        out.push_str(x);
    }
}

/// The text of a literal (rustc's `literal_to_string`).
pub fn lit_text(kind: u8, hashes: u8, sym: &str, suffix: Option<&str>) -> String {
    let mut s = String::with_capacity(sym.len() + 4 + (hashes as usize) * 2 + suffix.map_or(0, str::len));
    write_lit_text(&mut s, kind, hashes, sym, suffix);
    s
}

/// The expander's token kind of a bridge literal kind.
fn tok_kind(k: u8) -> u8 {
    match k {
        0 => kind::LIT_BYTE,
        1 => kind::LIT_CHAR,
        2 => kind::LIT_INT,
        3 => kind::LIT_FLOAT,
        4 => kind::LIT_STR,
        5 => kind::LIT_RAW_STR,
        6 => kind::LIT_BYTE_STR,
        7 => kind::LIT_RAW_BYTE_STR,
        8 => kind::LIT_C_STR,
        9 => kind::LIT_RAW_C_STR,
        _ => kind::ERROR,
    }
}

/// `(lo, hi)` of `text` for a token with span `s`: the span's own bytes when they hold this text with the same
/// spacing after them, else new text (followed by a space when the token is `Alone`), whose place in the sources is
/// recorded as the span's (`ext_site`: a panic's `Location`, `line!`).
#[inline]
fn pm_text_in(
    src: &mut Source,
    pm: Option<&mut ProcMacros>,
    s: PmSpan,
    text: &str,
    spacing: u8,
    last_ext: &mut (u32, Option<PmSpan>),
) -> (u32, u32) {
    let bytes = text.as_bytes();
    let fits = s.lo <= s.hi
        && (s.hi - s.lo) as usize == bytes.len()
        && (if s.lo >= EXT_BASE {
            ((s.hi - EXT_BASE) as usize) <= src.ext.len()
        } else {
            (s.hi as usize) <= src.base.len()
        });
    if fits && src.text(s.lo, s.hi) == bytes && super::input::spacing_after_src(src, s.lo, s.hi) == spacing {
        return (s.lo, s.hi);
    }
    let lo = (EXT_BASE as usize + src.ext.len()) as u32;
    let hi = lo + bytes.len() as u32;
    src.ext.extend_from_slice(bytes);
    if spacing == spacing::ALONE {
        src.ext.push(b' ');
    }
    if let Some(pm) = pm {
        let sp = if s.lo >= EXT_BASE {
            let base_sp = if last_ext.0 == s.lo {
                last_ext.1
            } else {
                let resolved = pm.ext_span(s.lo);
                *last_ext = (s.lo, resolved);
                resolved
            };
            base_sp.map(|x| PmSpan { ctx: s.ctx, ..x })
        } else {
            Some(s)
        };
        if let Some(sp) = sp.filter(|x| x.file != NO_FILE) {
            // Coalesce contiguous synthesized runs with the same `PmSpan` (common across `quote!` outputs),
            // keeping `ext_span(lo)` exact while shrinking `ext_pos` by ~10-30x.
            if let Some(last) = pm.ext_pos.last_mut()
                && last.2 == sp
                && lo <= last.1 + 1
            {
                last.1 = hi;
            } else {
                pm.ext_pos.push((lo, hi, sp));
            }
        }
    }
    (lo, hi)
}

impl Expander {
    /// Appends a macro's output `toks` for a call in crate `krate`; returns the first and end token.
    pub(crate) fn pm_append(&mut self, toks: &[PmTok], krate: u16) -> Result<(usize, usize), String> {
        self.pm_append_with_syms(toks, None, krate)
    }

    /// Like `pm_append`, using optional parallel pre-resolved symbol IDs (`pre_syms[j] != NO_SYM` skips `syms.intern`
    /// on already-known identifiers, lifetimes, and literal suffixes) and single-reservation raw-pointer column writes.
    pub(crate) fn pm_append_with_syms(
        &mut self,
        toks: &[PmTok],
        pre_syms: Option<&[u32]>,
        krate: u16,
    ) -> Result<(usize, usize), String> {
        let mut add = 0usize;
        for t in toks {
            add += match t.tag {
                tag::OP => t.text.len(),
                tag::LIT if (t.kind == 2 || t.kind == 3) && t.text.starts_with('-') => 2,
                _ => 1,
            };
        }
        let Expander { toks: out_toks, src, syms, pm, crates, .. } = self;
        let start = out_toks.len();
        out_toks.reserve(add);
        src.ext.reserve(toks.len().saturating_mul(4));
        // SAFETY: `add` elements were reserved past `start` on every column; `out_toks` is not resized until `set_len`.
        let (kp, fp, lp, hp, ap, cp) = unsafe {
            (
                out_toks.kind.as_mut_ptr().add(start),
                out_toks.flags.as_mut_ptr().add(start),
                out_toks.lo.as_mut_ptr().add(start),
                out_toks.hi.as_mut_ptr().add(start),
                out_toks.aux.as_mut_ptr().add(start),
                out_toks.ctx.as_mut_ptr().add(start),
            )
        };
        let mut w = 0usize;
        macro_rules! push_tok {
            ($k:expr, $fl:expr, $lo:expr, $hi:expr, $aux:expr, $ctx:expr) => {{
                debug_assert!(w < add);
                // SAFETY: `w < add` and `add` elements were reserved past `start` on all 6 columns.
                unsafe {
                    *kp.add(w) = $k;
                    *fp.add(w) = $fl;
                    *lp.add(w) = $lo;
                    *hp.add(w) = $hi;
                    *ap.add(w) = $aux;
                    *cp.add(w) = $ctx;
                }
                w += 1;
            }};
        }
        let mut open: Vec<(u8, bool)> = Vec::with_capacity(16);
        let mut scratch = String::with_capacity(64);
        let mut last_ext: (u32, Option<PmSpan>) = (u32::MAX, None);
        for (j, t) in toks.iter().enumerate() {
            let ctx = t.span.ctx;
            let next_op = toks.get(j + 1).is_some_and(|n| n.tag == tag::OP);
            match t.tag {
                tag::IDENT => {
                    if t.text == "$crate" {
                        let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, "$crate", t.spacing, &mut last_ext);
                        push_tok!(kind::IDENT, 0, lo, hi, DOLLAR_CRATE, ctx);
                    } else {
                        let aux = match pre_syms.and_then(|ps| ps.get(j).copied()).filter(|&id| id != NO_SYM) {
                            Some(id) => id,
                            None => syms.intern(src, t.text.as_bytes()),
                        };
                        let (lo, hi) = if t.raw {
                            scratch.clear();
                            scratch.push_str("r#");
                            scratch.push_str(&t.text);
                            pm_text_in(src, pm.as_deref_mut(), t.span, &scratch, t.spacing, &mut last_ext)
                        } else {
                            pm_text_in(src, pm.as_deref_mut(), t.span, &t.text, t.spacing, &mut last_ext)
                        };
                        push_tok!(kind::IDENT, if t.raw { F_RAW } else { 0 }, lo, hi, aux, ctx);
                    }
                }
                tag::LIFETIME => {
                    let aux = match pre_syms.and_then(|ps| ps.get(j).copied()).filter(|&id| id != NO_SYM) {
                        Some(id) => id,
                        None => syms.intern(src, t.text.as_bytes()),
                    };
                    scratch.clear();
                    scratch.push_str(if t.raw { "'r#" } else { "'" });
                    scratch.push_str(&t.text);
                    let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, &scratch, t.spacing, &mut last_ext);
                    push_tok!(kind::LIFETIME, if t.raw { F_RAW } else { 0 }, lo, hi, aux, ctx);
                }
                tag::LIT => {
                    let mut sym = t.text.as_str();
                    if (t.kind == 2 || t.kind == 3) && sym.starts_with('-') {
                        let (lo, hi) = src.add(b"-");
                        push_tok!(kind::PUNCT, 0, lo, hi, b'-' as u32, ctx);
                        sym = &sym[1..];
                    }
                    scratch.clear();
                    write_lit_text(&mut scratch, t.kind, t.hashes, sym, t.suffix.as_deref());
                    let aux = match &t.suffix {
                        Some(x) => match pre_syms.and_then(|ps| ps.get(j).copied()).filter(|&id| id != NO_SYM) {
                            Some(id) => id,
                            None => syms.intern(src, x.as_bytes()),
                        },
                        None => NO_SYM,
                    };
                    let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, &scratch, t.spacing, &mut last_ext);
                    push_tok!(tok_kind(t.kind), 0, lo, hi, aux, ctx);
                }
                tag::OP => {
                    let bytes = t.text.as_bytes();
                    let n = bytes.len();
                    if n == 1 {
                        let ch = bytes[0];
                        let joint = t.spacing == spacing::JOINT && next_op;
                        let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, &t.text, t.spacing, &mut last_ext);
                        push_tok!(kind::PUNCT, if joint { F_JOINT } else { 0 }, lo, hi, ch as u32, ctx);
                    } else {
                        let whole = (t.span.hi.wrapping_sub(t.span.lo)) as usize == n;
                        for (i, &ch) in bytes.iter().enumerate() {
                            let last = i + 1 == n;
                            let joint = !last || (t.spacing == spacing::JOINT && next_op);
                            let one = [ch];
                            let s = std::str::from_utf8(&one).unwrap_or("?");
                            let sp = if whole {
                                PmSpan { lo: t.span.lo + i as u32, hi: t.span.lo + i as u32 + 1, ..t.span }
                            } else {
                                t.span
                            };
                            let (lo, hi) = pm_text_in(
                                src,
                                pm.as_deref_mut(),
                                sp,
                                s,
                                if last { t.spacing } else { spacing::JOINT },
                                &mut last_ext,
                            );
                            push_tok!(kind::PUNCT, if joint { F_JOINT } else { 0 }, lo, hi, ch as u32, ctx);
                        }
                    }
                }
                tag::OPEN => {
                    let (k, text, invis) = match t.kind {
                        delim::PAREN => (kind::OPEN_PAREN, "(", false),
                        delim::BRACKET => (kind::OPEN_BRACKET, "[", false),
                        delim::BRACE => (kind::OPEN_BRACE, "{", false),
                        _ => (kind::OPEN_PAREN, "(", true),
                    };
                    let (lo, hi) = if invis {
                        src.add(b"(")
                    } else {
                        pm_text_in(src, pm.as_deref_mut(), t.span, text, spacing::JOINT_HIDDEN, &mut last_ext)
                    };
                    push_tok!(k, if invis { F_INVIS } else { 0 }, lo, hi, text.as_bytes()[0] as u32, ctx);
                    open.push((k, invis));
                }
                tag::CLOSE => {
                    let (k, invis) = open.pop().ok_or("proc macro output: unbalanced delimiters")?;
                    let (ck, text) = match k {
                        kind::OPEN_PAREN => (kind::CLOSE_PAREN, ")"),
                        kind::OPEN_BRACKET => (kind::CLOSE_BRACKET, "]"),
                        _ => (kind::CLOSE_BRACE, "}"),
                    };
                    let (lo, hi) = if invis {
                        src.add(b")")
                    } else {
                        pm_text_in(src, pm.as_deref_mut(), t.span, text, spacing::JOINT_HIDDEN, &mut last_ext)
                    };
                    push_tok!(ck, if invis { F_INVIS } else { 0 }, lo, hi, text.as_bytes()[0] as u32, ctx);
                }
                _ => {
                    scratch.clear();
                    match (t.block, t.raw) {
                        (false, false) => {
                            scratch.push_str("///");
                            scratch.push_str(&t.text);
                        }
                        (false, true) => {
                            scratch.push_str("//!");
                            scratch.push_str(&t.text);
                        }
                        (true, false) => {
                            scratch.push_str("/**");
                            scratch.push_str(&t.text);
                            scratch.push_str("*/");
                        }
                        (true, true) => {
                            scratch.push_str("/*!");
                            scratch.push_str(&t.text);
                            scratch.push_str("*/");
                        }
                    }
                    let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, &scratch, t.spacing, &mut last_ext);
                    let mut fl = 0;
                    if t.raw {
                        fl |= concorde_lex::TokenFlags::DOC_INNER;
                    }
                    if t.block {
                        fl |= concorde_lex::TokenFlags::DOC_BLOCK;
                    }
                    push_tok!(kind::DOC, fl, lo, hi, 0, ctx);
                }
            }
        }
        if !open.is_empty() {
            return Err("proc macro output: unbalanced delimiters".into());
        }
        debug_assert_eq!(w, add);
        let end = start + w;
        // SAFETY: `start..end` was fully initialized across all 6 columns.
        unsafe { out_toks.set_len(end) };
        let ed = crates.get(krate as usize).map_or(2021, |c| c.edition);
        concorde_lex::mark_edition(&out_toks.kind[start..end], &mut out_toks.flags[start..end], &out_toks.aux[start..end], ed);
        Ok((start, end))
    }
}
