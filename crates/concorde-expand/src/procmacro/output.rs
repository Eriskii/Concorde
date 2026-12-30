//! A macro's output tokens appended to the expander's: operators split into one-character punctuation (joint within
//! an operator, and after it when the macro made it joint before another operator), an invisible group as the
//! expander's invisible parentheses, a negative number as `-` and the number, and each token's text at its span when
//! the span's source text is that text (else new text), with the span's syntax context.

use super::*;
use crate::driver::Expander;
use crate::tok::*;

/// Writes the text of a literal (rustc's `literal_to_string`) into `out` without intermediate allocations.
fn write_lit_text(out: &mut String, kind: u8, hashes: u8, sym: &str, suffix: Option<&str>) {
    let spec = match kind {
        0 => Some(("b", '\'', false)),
        1 => Some(("", '\'', false)),
        4 => Some(("", '"', false)),
        5 => Some(("r", '"', true)),
        6 => Some(("b", '"', false)),
        7 => Some(("br", '"', true)),
        8 => Some(("c", '"', false)),
        9 => Some(("cr", '"', true)),
        _ => None,
    };
    if let Some((prefix, quote, raw)) = spec {
        out.push_str(prefix);
        if raw {
            for _ in 0..hashes {
                out.push('#');
            }
        }
        out.push(quote);
        out.push_str(sym);
        out.push(quote);
        if raw {
            for _ in 0..hashes {
                out.push('#');
            }
        }
    } else {
        out.push_str(sym);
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

/// Pre-converted proc-macro output staged in parallel (`Expander::pm_stage_outputs`) for fast serial commit into
/// `Expander::{toks, src, syms, pm}` in exact deterministic job order.
pub(crate) struct StagedPmOut {
    pub(crate) toks: Toks,
    pub(crate) ext_bytes: Vec<u8>,
    pub(crate) ext_pos: Vec<(u32, u32, PmSpan)>,
    /// Unique brand-new symbol byte ranges `(slo, shi)` in `new_sym_buf`, recorded in exact first-appearance order.
    pub(crate) new_sym_texts: Vec<(u32, u32)>,
    /// Token patches `(tok_off, unique_idx)` referencing `new_sym_texts`.
    pub(crate) new_syms: Vec<(u32, u32)>,
    pub(crate) new_sym_buf: Vec<u8>,
    pub(crate) local_base: u32,
}

impl StagedPmOut {
    /// Interns every unique brand-new symbol once in exact first-appearance order and patches `self.toks.aux` in O(1).
    pub(crate) fn resolve_new_syms(&mut self, syms: &mut Symbols, src: &mut Source) {
        if self.new_syms.is_empty() {
            return;
        }
        let n_uniq = self.new_sym_texts.len();
        let mut stack = [0u32; 64];
        let mut heap: Vec<u32> = Vec::new();
        let ids: &mut [u32] = if n_uniq <= stack.len() {
            &mut stack[..n_uniq]
        } else {
            heap.resize(n_uniq, 0);
            &mut heap
        };
        for (slot, &(slo, shi)) in ids.iter_mut().zip(&self.new_sym_texts) {
            *slot = syms.intern(src, &self.new_sym_buf[slo as usize..shi as usize]);
        }
        for &(tok_off, uniq_idx) in &self.new_syms {
            self.toks.aux[tok_off as usize] = ids[uniq_idx as usize];
        }
        self.new_sym_texts = Vec::new();
        self.new_syms = Vec::new();
        self.new_sym_buf = Vec::new();
    }
}

/// Like `pm_text_in`, reading immutable `src` / `pm` and writing any synthesized bytes into job-local `ext_bytes`
/// starting at `local_base = EXT_BASE + src.ext.len()`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn pm_stage_text(
    src: &Source,
    pm: Option<&ProcMacros>,
    local_base: u32,
    ext_bytes: &mut Vec<u8>,
    ext_pos: &mut Vec<(u32, u32, PmSpan)>,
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
    let lo = local_base.wrapping_add(ext_bytes.len() as u32);
    let hi = lo.wrapping_add(bytes.len() as u32);
    ext_bytes.extend_from_slice(bytes);
    if spacing == spacing::ALONE {
        ext_bytes.push(b' ');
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
            if let Some(last) = ext_pos.last_mut()
                && last.2 == sp
                && lo <= last.1 + 1
            {
                last.1 = hi;
            } else {
                ext_pos.push((lo, hi, sp));
            }
        }
    }
    (lo, hi)
}

/// Fast direct-mapped hash for L1 symbol caching across repetitive proc-macro outputs (`TyEncodable`,
/// `HashStable`, `serde`, `bevy_reflect`).
#[inline(always)]
fn sym_cache_hash(b: &[u8]) -> usize {
    let n = b.len();
    if n == 0 {
        return 0;
    }
    ((b[0] as usize).wrapping_mul(0x9E37_79B1)
        ^ (b[n - 1] as usize).wrapping_mul(0x85EB_CA6B)
        ^ (b[n >> 1] as usize).wrapping_mul(0xC2B2_AE35)
        ^ n.wrapping_mul(0x27D4_EB2D))
        >> 16
}

/// Per-worker direct-mapped symbol cache size in `pm_stage_outputs` (kept warm across all jobs a worker stages).
const STAGE_SYM_CACHE: usize = 1024;
const STAGE_SYM_MASK: usize = STAGE_SYM_CACHE - 1;

impl Expander {
    /// Stages all eligible `Ok` proc-macro outputs in parallel across `self.pool` (symbol `peek`, text/span
    /// staging, `ext_pos` coalescing, delimiter matching, and `mark_edition`) when total output tokens >= 2048.
    /// Converts successful proc-macro token streams into compact [`StagedPmOut`] buffers in parallel across
    /// `self.pool`, draining and dropping each staged `Vec<PmTok>` (and its heap `String`s) on the worker core the
    /// instant `pm_stage_one` finishes so hundreds of MB of transient proc-macro tokens are freed BEFORE `toks`/
    /// `src.ext` reservation and fragment parsing.
    pub(crate) fn pm_stage_outputs(
        &mut self,
        job_nodes: &[u32],
        results: &mut [Option<Result<PmOut, String>>],
    ) -> Vec<Option<Result<StagedPmOut, String>>> {
        let mut total = 0usize;
        let mut work: Vec<(usize, usize)> = Vec::new();
        for (j, r) in results.iter().enumerate() {
            if let Some(Ok(p)) = r.as_ref()
                && !p.diags.iter().any(|d| d.0 == 0)
                && let Ok(toks) = p.tokens.as_ref()
                && !toks.is_empty()
            {
                total += toks.len();
                work.push((j, toks.len()));
            }
        }
        if total < 2048 || work.len() < 2 {
            return Vec::new();
        }
        let _span = concorde_cpu::trace::span("pm_turn: stage outputs (parallel)");
        self.syms.prepare(&self.src);
        // Largest outputs first so mega-derives (`serde`, `bevy_reflect`) start immediately and avoid tail stragglers.
        work.sort_unstable_by_key(|&(_, len)| std::cmp::Reverse(len));
        // Move each staged `Vec<PmTok>` out of `results` (leaving `Ok(Vec::new())` so `pm_received_ref` / `pm_received`
        // still observe `Ok(_)` + any warnings/notes) so workers drop each `Vec<PmTok>` in parallel right after staging.
        let mut work_toks: Vec<Option<Vec<PmTok>>> = work
            .iter()
            .map(|&(j, _)| {
                let p = results[j].as_mut().and_then(|o| o.as_mut().ok()).expect("work entry belongs to Ok PmOut");
                let toks = p.tokens.as_mut().expect("work entry belongs to Ok tokens");
                Some(std::mem::take(toks))
            })
            .collect();
        let toks_ptr = crate::driver::jobs::SyncSlotPtr::new(work_toks.as_mut_ptr());
        let local_base = (EXT_BASE as usize + self.src.ext.len()) as u32;
        let this: &Expander = &*self;
        let staged = this.par_map_blocks_with(
            work.len(),
            1,
            total / 32,
            || vec![(&b""[..], NO_SYM); STAGE_SYM_CACHE],
            |sym_cache, wi| {
                let j = work[wi].0;
                // SAFETY: each `wi` in `0..work.len()` is claimed strictly once by `par_map_blocks_with`.
                let toks = unsafe { (*toks_ptr.get_mut(wi)).take().expect("staged toks claimed once") };
                let krate = this.crate_of(job_nodes[j]);
                let res = this.pm_stage_one(&toks, krate, local_base, sym_cache);
                drop(toks);
                res
            },
        );
        let mut out: Vec<Option<Result<StagedPmOut, String>>> = (0..results.len()).map(|_| None).collect();
        for ((j, _), res) in work.into_iter().zip(staged) {
            out[j] = Some(res);
        }
        out
    }

    /// Releases proc-macro input `jobs` (`Vec<PmJob>`, whose `input`/`attr` hold `PmTok` heap `String`s) on a
    /// tracked `Qos::Utility` background thread once `pm_expand_many` returns, overlapping deallocation with
    /// `pm_stage_outputs` instead of blocking the critical path.
    pub(crate) fn drop_pm_jobs_bg(&mut self, jobs: Vec<PmJob>, total_toks: usize) {
        if total_toks >= 8192 && !concorde_cpu::is_beside() {
            self.push_bg_drop(std::thread::spawn(move || {
                concorde_cpu::Qos::Utility.set_current();
                drop(jobs);
            }));
        } else {
            drop(jobs);
        }
    }

    fn pm_stage_one<'a, 't>(
        &'a self,
        toks: &'t [PmTok],
        krate: u16,
        local_base: u32,
        sym_cache: &mut [(&'a [u8], u32)],
    ) -> Result<StagedPmOut, String> {
        let mut add = 0usize;
        for t in toks {
            add += match t.tag {
                tag::OP => t.text.len(),
                tag::LIT if (t.kind == 2 || t.kind == 3) && t.text.starts_with('-') => 2,
                _ => 1,
            };
        }
        let mut out = Toks::default();
        out.reserve(add);
        // SAFETY: `add` elements were reserved on all 6 columns; `out` is not resized until `set_len(w)` below.
        let (kp, fp, lp, hp, ap, cp) = (
            out.kind.as_mut_ptr(),
            out.flags.as_mut_ptr(),
            out.lo.tail_mut().as_mut_ptr(),
            out.hi.tail_mut().as_mut_ptr(),
            out.aux.as_mut_ptr(),
            out.ctx.as_mut_ptr(),
        );
        let mut w = 0usize;
        macro_rules! push_tok {
            ($k:expr, $fl:expr, $lo:expr, $hi:expr, $aux:expr, $ctx:expr) => {{
                debug_assert!(w < add);
                // SAFETY: `w < add` and `add` elements were reserved on all 6 columns.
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
        let mut ext_bytes: Vec<u8> = Vec::with_capacity(toks.len().saturating_mul(4));
        let mut ext_pos: Vec<(u32, u32, PmSpan)> = Vec::new();
        let mut new_sym_texts: Vec<(u32, u32)> = Vec::new();
        let mut new_syms: Vec<(u32, u32)> = Vec::new();
        let mut new_sym_buf: Vec<u8> = Vec::new();
        let mut new_sym_map: FxMap<&'t [u8], u32> = FxMap::default();
        let mut open: Vec<(u8, bool)> = Vec::with_capacity(16);
        let mut scratch = String::with_capacity(64);
        let mut last_ext: (u32, Option<PmSpan>) = (u32::MAX, None);
        let src = &self.src;
        let pm = self.pm.as_deref();
        let syms = &self.syms;
        let mut push_sym = |tok_off: usize, bytes: &'t [u8]| -> u32 {
            let slot = sym_cache_hash(bytes) & STAGE_SYM_MASK;
            let cached = sym_cache[slot];
            if cached.1 != NO_SYM && cached.0 == bytes {
                return cached.1;
            }
            if let Some(id) = syms.peek(src, bytes) {
                sym_cache[slot] = (syms.text(src, id), id);
                id
            } else {
                let uniq_idx = if let Some(&existing) = new_sym_map.get(bytes) {
                    existing
                } else {
                    let slo = new_sym_buf.len() as u32;
                    new_sym_buf.extend_from_slice(bytes);
                    let shi = new_sym_buf.len() as u32;
                    let idx = new_sym_texts.len() as u32;
                    new_sym_texts.push((slo, shi));
                    // Reborrow from `toks` (`&[PmTok]` outlives `new_sym_map`).
                    new_sym_map.insert(bytes, idx);
                    idx
                };
                new_syms.push((tok_off as u32, uniq_idx));
                NO_SYM
            }
        };
        let add_local = |ext_bytes: &mut Vec<u8>, b: &[u8]| -> (u32, u32) {
            let lo = local_base.wrapping_add(ext_bytes.len() as u32);
            ext_bytes.extend_from_slice(b);
            (lo, lo.wrapping_add(b.len() as u32))
        };
        for (j, t) in toks.iter().enumerate() {
            let ctx = t.span.ctx;
            match t.tag {
                tag::IDENT => {
                    if t.text == "$crate" {
                        let (lo, hi) = pm_stage_text(
                            src,
                            pm,
                            local_base,
                            &mut ext_bytes,
                            &mut ext_pos,
                            t.span,
                            "$crate",
                            t.spacing,
                            &mut last_ext,
                        );
                        push_tok!(kind::IDENT, 0, lo, hi, DOLLAR_CRATE, ctx);
                    } else {
                        let aux = push_sym(w, t.text.as_bytes());
                        let (lo, hi) = if t.raw {
                            scratch.clear();
                            scratch.push_str("r#");
                            scratch.push_str(&t.text);
                            pm_stage_text(
                                src,
                                pm,
                                local_base,
                                &mut ext_bytes,
                                &mut ext_pos,
                                t.span,
                                &scratch,
                                t.spacing,
                                &mut last_ext,
                            )
                        } else {
                            pm_stage_text(
                                src,
                                pm,
                                local_base,
                                &mut ext_bytes,
                                &mut ext_pos,
                                t.span,
                                &t.text,
                                t.spacing,
                                &mut last_ext,
                            )
                        };
                        push_tok!(kind::IDENT, if t.raw { F_RAW } else { 0 }, lo, hi, aux, ctx);
                    }
                }
                tag::LIFETIME => {
                    let aux = push_sym(w, t.text.as_bytes());
                    scratch.clear();
                    scratch.push_str(if t.raw { "'r#" } else { "'" });
                    scratch.push_str(&t.text);
                    let (lo, hi) = pm_stage_text(
                        src,
                        pm,
                        local_base,
                        &mut ext_bytes,
                        &mut ext_pos,
                        t.span,
                        &scratch,
                        t.spacing,
                        &mut last_ext,
                    );
                    push_tok!(kind::LIFETIME, if t.raw { F_RAW } else { 0 }, lo, hi, aux, ctx);
                }
                tag::LIT => {
                    let mut sym = t.text.as_str();
                    if (t.kind == 2 || t.kind == 3) && sym.starts_with('-') {
                        let (lo, hi) = add_local(&mut ext_bytes, b"-");
                        push_tok!(kind::PUNCT, 0, lo, hi, b'-' as u32, ctx);
                        sym = &sym[1..];
                    }
                    scratch.clear();
                    write_lit_text(&mut scratch, t.kind, t.hashes, sym, t.suffix.as_deref());
                    let aux = t.suffix.as_ref().map_or(NO_SYM, |x| push_sym(w, x.as_bytes()));
                    let (lo, hi) = pm_stage_text(
                        src,
                        pm,
                        local_base,
                        &mut ext_bytes,
                        &mut ext_pos,
                        t.span,
                        &scratch,
                        t.spacing,
                        &mut last_ext,
                    );
                    push_tok!(tok_kind(t.kind), 0, lo, hi, aux, ctx);
                }
                tag::OP => {
                    let bytes = t.text.as_bytes();
                    let n = bytes.len();
                    let joint_next = t.spacing == spacing::JOINT && toks.get(j + 1).is_some_and(|n| n.tag == tag::OP);
                    if n == 1 {
                        let ch = bytes[0];
                        let (lo, hi) = pm_stage_text(
                            src,
                            pm,
                            local_base,
                            &mut ext_bytes,
                            &mut ext_pos,
                            t.span,
                            &t.text,
                            t.spacing,
                            &mut last_ext,
                        );
                        push_tok!(kind::PUNCT, if joint_next { F_JOINT } else { 0 }, lo, hi, ch as u32, ctx);
                    } else {
                        let whole = t.span.lo <= t.span.hi && (t.span.hi - t.span.lo) as usize == n;
                        for (i, &ch) in bytes.iter().enumerate() {
                            let last = i + 1 == n;
                            let joint = !last || joint_next;
                            let one = [ch];
                            let s = std::str::from_utf8(&one).unwrap_or("?");
                            let sp = if whole {
                                let lo = t.span.lo.saturating_add(i as u32);
                                PmSpan { lo, hi: lo.saturating_add(1), ..t.span }
                            } else {
                                t.span
                            };
                            let (lo, hi) = pm_stage_text(
                                src,
                                pm,
                                local_base,
                                &mut ext_bytes,
                                &mut ext_pos,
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
                        add_local(&mut ext_bytes, b"(")
                    } else {
                        pm_stage_text(
                            src,
                            pm,
                            local_base,
                            &mut ext_bytes,
                            &mut ext_pos,
                            t.span,
                            text,
                            spacing::JOINT_HIDDEN,
                            &mut last_ext,
                        )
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
                        add_local(&mut ext_bytes, b")")
                    } else {
                        pm_stage_text(
                            src,
                            pm,
                            local_base,
                            &mut ext_bytes,
                            &mut ext_pos,
                            t.span,
                            text,
                            spacing::JOINT_HIDDEN,
                            &mut last_ext,
                        )
                    };
                    push_tok!(ck, if invis { F_INVIS } else { 0 }, lo, hi, text.as_bytes()[0] as u32, ctx);
                }
                _ => {
                    scratch.clear();
                    scratch.push_str(match (t.block, t.raw) {
                        (false, false) => "///",
                        (false, true) => "//!",
                        (true, false) => "/**",
                        (true, true) => "/*!",
                    });
                    scratch.push_str(&t.text);
                    if t.block {
                        scratch.push_str("*/");
                    }
                    let (lo, hi) = pm_stage_text(
                        src,
                        pm,
                        local_base,
                        &mut ext_bytes,
                        &mut ext_pos,
                        t.span,
                        &scratch,
                        t.spacing,
                        &mut last_ext,
                    );
                    let fl = (if t.raw { concorde_lex::TokenFlags::DOC_INNER } else { 0 })
                        | (if t.block { concorde_lex::TokenFlags::DOC_BLOCK } else { 0 });
                    push_tok!(kind::DOC, fl, lo, hi, 0, ctx);
                }
            }
        }
        if !open.is_empty() {
            return Err("proc macro output: unbalanced delimiters".into());
        }
        debug_assert_eq!(w, add);
        // SAFETY: `0..w` was fully initialized across all 6 columns.
        unsafe { out.set_len(w) };
        let ed = self.crates.get(krate as usize).map_or(2021, |c| c.edition);
        concorde_lex::mark_edition(&out.kind, &mut out.flags, &out.aux, ed);
        Ok(StagedPmOut { toks: out, ext_bytes, ext_pos, new_sym_texts, new_syms, new_sym_buf, local_base })
    }

    /// Commits a pre-staged `StagedPmOut`'s symbols, synthesized source bytes, and `ext_pos` spans in exact
    /// deterministic order without touching `self.toks`, returning `(toks, local_base, shift, has_local)` for
    /// deferred parallel copy into `self.toks`.
    pub(crate) fn pm_prepare_staged(&mut self, mut staged: StagedPmOut) -> (Toks, u32, u32, bool) {
        staged.resolve_new_syms(&mut self.syms, &mut self.src);
        let local_base = staged.local_base;
        let shift = (EXT_BASE as usize + self.src.ext.len()).wrapping_sub(local_base as usize) as u32;
        let has_local = !staged.ext_bytes.is_empty();
        if has_local {
            self.src.ext.extend_from_slice(&staged.ext_bytes);
        }
        if let Some(pm) = self.pm.as_mut()
            && !staged.ext_pos.is_empty()
        {
            pm.ext_pos.reserve(staged.ext_pos.len());
            let mut iter = staged.ext_pos.into_iter();
            if let Some((mut lo, mut hi, sp)) = iter.next() {
                lo = lo.wrapping_add(shift);
                hi = hi.wrapping_add(shift);
                if let Some(last) = pm.ext_pos.last_mut()
                    && last.2 == sp
                    && lo <= last.1 + 1
                {
                    last.1 = hi;
                } else {
                    pm.ext_pos.push((lo, hi, sp));
                }
                if shift == 0 {
                    pm.ext_pos.extend(iter);
                } else {
                    pm.ext_pos.extend(iter.map(|(a, b, sp)| (a.wrapping_add(shift), b.wrapping_add(shift), sp)));
                }
            }
        }
        (staged.toks, local_base, shift, has_local)
    }

    /// Commits a pre-staged `StagedPmOut` into `self.{syms, src, pm, toks}` in exact deterministic order.
    #[cfg(test)]
    pub(crate) fn pm_commit_staged(&mut self, staged: StagedPmOut) -> (usize, usize) {
        let (toks, local_base, shift, has_local) = self.pm_prepare_staged(staged);
        let start = self.toks.len();
        let n = toks.len();
        self.toks.kind.extend_from_slice(&toks.kind);
        self.toks.flags.extend_from_slice(&toks.flags);
        self.toks.aux.extend_from_slice(&toks.aux);
        self.toks.ctx.extend_from_slice(&toks.ctx);
        if shift == 0 || !has_local {
            self.toks.lo.extend_from_col(&toks.lo);
            self.toks.hi.extend_from_col(&toks.hi);
        } else {
            self.toks.lo.reserve(n);
            self.toks.hi.reserve(n);
            for (&lo, &hi) in toks.lo.iter().zip(toks.hi.iter()) {
                let adj = if lo >= local_base { shift } else { 0 };
                self.toks.lo.push(lo.wrapping_add(adj));
                self.toks.hi.push(hi.wrapping_add(adj));
            }
        }
        (start, start + n)
    }

    /// Appends a macro's output `toks` for a call in crate `krate`; returns the first and end token.
    pub(crate) fn pm_append<'a>(&mut self, toks: &'a [PmTok], krate: u16) -> Result<(usize, usize), String> {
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
        src.ext.reserve(toks.len().saturating_mul(6));
        // SAFETY: `add` elements were reserved past `start` on every column; `out_toks` is not resized until `set_len`.
        let (kp, fp, lp, hp, ap, cp) = unsafe {
            (
                out_toks.kind.as_mut_ptr().add(start),
                out_toks.flags.as_mut_ptr().add(start),
                out_toks.lo.tail_end_mut_ptr(),
                out_toks.hi.tail_end_mut_ptr(),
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
        let mut sym_cache: [(&'a [u8], u32); 256] = [(&[], NO_SYM); 256];
        let mut intern_sym = |syms: &mut Symbols, src: &mut Source, _j: usize, bytes: &'a [u8]| -> u32 {
            let slot = sym_cache_hash(bytes) & 255;
            let cached = sym_cache[slot];
            if cached.1 != NO_SYM && cached.0 == bytes {
                return cached.1;
            }
            let id = syms.intern(src, bytes);
            sym_cache[slot] = (bytes, id);
            id
        };
        for (j, t) in toks.iter().enumerate() {
            let ctx = t.span.ctx;
            match t.tag {
                tag::IDENT => {
                    if t.text == "$crate" {
                        let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, "$crate", t.spacing, &mut last_ext);
                        push_tok!(kind::IDENT, 0, lo, hi, DOLLAR_CRATE, ctx);
                    } else {
                        let aux = intern_sym(syms, src, j, t.text.as_bytes());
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
                    let aux = intern_sym(syms, src, j, t.text.as_bytes());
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
                    let aux = t.suffix.as_ref().map_or(NO_SYM, |x| intern_sym(syms, src, j, x.as_bytes()));
                    let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, &scratch, t.spacing, &mut last_ext);
                    push_tok!(tok_kind(t.kind), 0, lo, hi, aux, ctx);
                }
                tag::OP => {
                    let bytes = t.text.as_bytes();
                    let n = bytes.len();
                    let joint_next = t.spacing == spacing::JOINT && toks.get(j + 1).is_some_and(|n| n.tag == tag::OP);
                    if n == 1 {
                        let ch = bytes[0];
                        let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, &t.text, t.spacing, &mut last_ext);
                        push_tok!(kind::PUNCT, if joint_next { F_JOINT } else { 0 }, lo, hi, ch as u32, ctx);
                    } else {
                        let whole = t.span.lo <= t.span.hi && (t.span.hi - t.span.lo) as usize == n;
                        for (i, &ch) in bytes.iter().enumerate() {
                            let last = i + 1 == n;
                            let joint = !last || joint_next;
                            let one = [ch];
                            let s = std::str::from_utf8(&one).unwrap_or("?");
                            let sp = if whole {
                                let lo = t.span.lo.saturating_add(i as u32);
                                PmSpan { lo, hi: lo.saturating_add(1), ..t.span }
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
                    scratch.push_str(match (t.block, t.raw) {
                        (false, false) => "///",
                        (false, true) => "//!",
                        (true, false) => "/**",
                        (true, true) => "/*!",
                    });
                    scratch.push_str(&t.text);
                    if t.block {
                        scratch.push_str("*/");
                    }
                    let (lo, hi) = pm_text_in(src, pm.as_deref_mut(), t.span, &scratch, t.spacing, &mut last_ext);
                    let fl = (if t.raw { concorde_lex::TokenFlags::DOC_INNER } else { 0 })
                        | (if t.block { concorde_lex::TokenFlags::DOC_BLOCK } else { 0 });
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::ExpandInput;

    #[test]
    fn wave122_stage_dedup_new_syms_matches_pm_append() {
        let make_ex = || {
            Expander::new(ExpandInput {
                toks: Toks::default(),
                src: Source::new(b"fn seed() {}".to_vec()),
                syms: Symbols::default(),
                arena: crate::arena::Arena::default(),
                crates: vec![],
            })
        };
        let sp = PmSpan { lo: 0, hi: 0, ctx: 0, file: NO_FILE };
        let ident = |s: &str| PmTok { tag: tag::IDENT, text: s.to_owned(), spacing: spacing::ALONE, span: sp, ..Default::default() };
        let op = |s: &str, spacing: u8| PmTok { tag: tag::OP, text: s.to_owned(), spacing, span: sp, ..Default::default() };
        let toks = vec![
            ident("__gen_alpha"),
            op("::", spacing::ALONE),
            ident("__gen_beta"),
            op("+", spacing::JOINT),
            op("=", spacing::ALONE),
            ident("__gen_alpha"),
            ident("__gen_gamma"),
            ident("__gen_beta"),
            PmTok { tag: tag::LIT, kind: 2, text: "-42".to_owned(), suffix: Some("__gen_suf".to_owned()), spacing: spacing::ALONE, span: sp, ..Default::default() },
            PmTok { tag: tag::LIT, kind: 2, text: "7".to_owned(), suffix: Some("__gen_suf".to_owned()), spacing: spacing::ALONE, span: sp, ..Default::default() },
        ];

        let mut ex_serial = make_ex();
        let (s0, s1) = ex_serial.pm_append(&toks, 0).expect("serial pm_append");

        let mut ex_staged = make_ex();
        ex_staged.syms.prepare(&ex_staged.src);
        let mut cache = vec![(&b""[..], NO_SYM); STAGE_SYM_CACHE];
        let local_base = (EXT_BASE as usize + ex_staged.src.ext.len()) as u32;
        let staged = ex_staged.pm_stage_one(&toks, 0, local_base, &mut cache).expect("pm_stage_one");
        // 4 unique new symbols (`__gen_alpha`, `__gen_beta`, `__gen_gamma`, `__gen_suf`) across 7 occurrences.
        assert_eq!(staged.new_sym_texts.len(), 4);
        assert_eq!(staged.new_syms.len(), 7);
        let (p0, p1) = ex_staged.pm_commit_staged(staged);

        assert_eq!((p0, p1), (s0, s1));
        assert_eq!(ex_staged.toks.kind, ex_serial.toks.kind);
        assert_eq!(ex_staged.toks.flags, ex_serial.toks.flags);
        assert_eq!(ex_staged.toks.aux, ex_serial.toks.aux);
        assert_eq!(ex_staged.toks.ctx, ex_serial.toks.ctx);
        for i in p0..p1 {
            assert_eq!(
                ex_staged.src.text(ex_staged.toks.lo[i], ex_staged.toks.hi[i]),
                ex_serial.src.text(ex_serial.toks.lo[i], ex_serial.toks.hi[i]),
                "token {i} text mismatch"
            );
        }
    }
}
