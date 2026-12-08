//! Parsing iterator sources, closures, adapters, `.zip()`/`.chain()` drivers, and consumers.

use std::collections::HashMap;

use super::{IterAdapter, IterBaseKind, IterClosure, IterConsumer, IterDriver, ParsedIterChain, SimpleIterSrc};
use crate::modules::flatten::is_rust_keyword_or_prim;
use crate::modules::pretok::{
    Delim, PreTok, PreTokKind, lex_pre_tokens, skip_balanced_group, split_iter_call_args, split_top_level_commas,
};

pub(crate) fn classify_iter_base_method(name: &str) -> Option<(IterBaseKind, usize)> {
    match name {
        "iter" => Some((IterBaseKind::Iter, 0)),
        "iter_mut" => Some((IterBaseKind::IterMut, 0)),
        "keys" => Some((IterBaseKind::BTreeMapKeys, 0)),
        "values" => Some((IterBaseKind::BTreeMapValues, 0)),
        "into_keys" => Some((IterBaseKind::BTreeMapIntoKeys, 0)),
        "into_values" => Some((IterBaseKind::BTreeMapIntoValues, 0)),
        "bytes" => Some((IterBaseKind::Bytes, 0)),
        "chars" => Some((IterBaseKind::Chars, 0)),
        "char_indices" => Some((IterBaseKind::CharIndices, 0)),
        "lines" => Some((IterBaseKind::Lines, 0)),
        "split_whitespace" => Some((IterBaseKind::SplitWhitespace, 0)),
        "split_ascii_whitespace" => Some((IterBaseKind::SplitAsciiWhitespace, 0)),
        "split" => Some((IterBaseKind::Split, 1)),
        "rsplit" => Some((IterBaseKind::RSplit, 1)),
        "splitn" => Some((IterBaseKind::SplitN, 2)),
        "rsplitn" => Some((IterBaseKind::RSplitN, 2)),
        "split_terminator" => Some((IterBaseKind::SplitTerminator, 1)),
        "rsplit_terminator" => Some((IterBaseKind::RSplitTerminator, 1)),
        "match_indices" => Some((IterBaseKind::MatchIndices, 1)),
        "split_inclusive" => Some((IterBaseKind::SliceSplitInclusive, 1)),
        "chunk_by" => Some((IterBaseKind::SliceChunkBy, 1)),
        "drain" => Some((IterBaseKind::Drain, 1)),
        "splice" => Some((IterBaseKind::VecSplice, 2)),
        "union" => Some((IterBaseKind::HashSetUnion, 1)),
        "intersection" => Some((IterBaseKind::HashSetIntersection, 1)),
        "difference" => Some((IterBaseKind::HashSetDifference, 1)),
        "symmetric_difference" => Some((IterBaseKind::HashSetSymDiff, 1)),
        "windows" => Some((IterBaseKind::Windows, 1)),
        "chunks" => Some((IterBaseKind::Chunks, 1)),
        "chunks_mut" => Some((IterBaseKind::ChunksMut, 1)),
        "chunks_exact" => Some((IterBaseKind::ChunksExact, 1)),
        "chunks_exact_mut" => Some((IterBaseKind::ChunksExactMut, 1)),
        "rchunks" => Some((IterBaseKind::RChunks, 1)),
        "rchunks_exact" => Some((IterBaseKind::RChunksExact, 1)),
        _ => None,
    }
}

pub(crate) fn refine_iter_base_kind(
    bk: IterBaseKind,
    recv_toks: &[PreTok],
    inner_arg: &[PreTok],
    col_kinds: &HashMap<String, &'static str>,
) -> IterBaseKind {
    if matches!(bk, IterBaseKind::Split) && parse_iter_closure(inner_arg).is_some_and(|cl| cl.params.len() == 1) {
        return IterBaseKind::SliceSplit;
    }
    if matches!(bk, IterBaseKind::RSplit) && parse_iter_closure(inner_arg).is_some_and(|cl| cl.params.len() == 1) {
        return IterBaseKind::SliceRSplit;
    }
    if matches!(bk, IterBaseKind::SplitN | IterBaseKind::RSplitN) {
        let sp = split_iter_call_args(inner_arg);
        if sp.len() == 2 && parse_iter_closure(&sp[1]).is_some_and(|cl| cl.params.len() == 1) {
            return if bk == IterBaseKind::SplitN { IterBaseKind::SliceSplitN } else { IterBaseKind::SliceRSplitN };
        }
    }
    if matches!(bk, IterBaseKind::SliceSplitInclusive)
        && parse_iter_closure(inner_arg).is_none_or(|cl| cl.params.len() != 1)
    {
        return IterBaseKind::StrSplitInclusive;
    }
    if recv_toks.len() == 1 && recv_toks[0].kind == PreTokKind::Ident {
        if let Some(&ck) = col_kinds.get(&recv_toks[0].text) {
            return match (bk, ck) {
                (IterBaseKind::Iter, "BTreeMap") => IterBaseKind::BTreeMapIter,
                (IterBaseKind::Iter, "BTreeSet") => IterBaseKind::BTreeSetIter,
                (IterBaseKind::Iter, "HashMap") => IterBaseKind::HashMapIter,
                (IterBaseKind::Iter, "HashSet") => IterBaseKind::HashSetIter,
                (IterBaseKind::Iter, "VecDeque") => IterBaseKind::VecDequeIter,
                (IterBaseKind::BTreeMapKeys, "HashMap") => IterBaseKind::HashMapKeys,
                (IterBaseKind::BTreeMapValues, "HashMap") => IterBaseKind::HashMapValues,
                (IterBaseKind::BTreeMapIntoKeys, "HashMap") => IterBaseKind::HashMapIntoKeys,
                (IterBaseKind::BTreeMapIntoValues, "HashMap") => IterBaseKind::HashMapIntoValues,
                (IterBaseKind::Drain, "String") => IterBaseKind::StrDrain,
                (IterBaseKind::HashSetUnion, "BTreeSet") => IterBaseKind::BTreeSetUnion,
                (IterBaseKind::HashSetIntersection, "BTreeSet") => IterBaseKind::BTreeSetIntersection,
                (IterBaseKind::HashSetDifference, "BTreeSet") => IterBaseKind::BTreeSetDifference,
                (IterBaseKind::HashSetSymDiff, "BTreeSet") => IterBaseKind::BTreeSetSymDiff,
                _ => bk,
            };
        }
    }
    bk
}

/// Split a call argument list on top-level commas, respecting nested delimiters (`()`, `[]`, `{}`),
/// turbofish angle brackets (`::<A, B>`), AND closure parameter lists (`|a, b| ...` / `move |a, b| ...`).

pub(crate) fn parse_iter_closure(toks: &[PreTok]) -> Option<IterClosure> {
    let mut i = 0usize;
    let n = toks.len();
    if i < n && toks[i].is_ident("move") {
        i += 1;
    }
    if i >= n {
        return None;
    }
    if toks[i].is_punct("||") {
        let body = toks[i + 1..].to_vec();
        if body.is_empty() {
            return None;
        }
        return Some(IterClosure { params: Vec::new(), body });
    }
    if !toks[i].is_punct("|") {
        return None;
    }
    let p_start = i + 1;
    let mut p = p_start;
    let mut d = 0usize;
    while p < n {
        if Delim::from_open(toks[p].kind).is_some() {
            d += 1;
        } else if matches!(toks[p].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && toks[p].is_punct("|") {
            break;
        }
        p += 1;
    }
    if p >= n || !toks[p].is_punct("|") {
        return None;
    }
    let param_toks = &toks[p_start..p];
    let body = toks[p + 1..].to_vec();
    if body.is_empty() {
        return None;
    }
    let raw_params = if param_toks.is_empty() { Vec::new() } else { split_top_level_commas(param_toks) };
    // Strip optional `: Type` annotation on each parameter so `let <pat> = ...;` is valid.
    let mut params = Vec::with_capacity(raw_params.len());
    for rp in raw_params {
        let mut cut = rp.len();
        let mut pd = 0usize;
        for (idx, t) in rp.iter().enumerate() {
            if Delim::from_open(t.kind).is_some() {
                pd += 1;
            } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                pd = pd.saturating_sub(1);
            } else if pd == 0 && t.is_punct(":") {
                cut = idx;
                break;
            }
        }
        params.push(rp[..cut].to_vec());
    }
    Some(IterClosure { params, body })
}

/// Skip optional `::<TypeArgs>` turbofish starting at `p`, returning `(Some(type_args), next_p)` or `(None, p)`.
pub(crate) fn parse_opt_turbofish(tokens: &[PreTok], p: usize) -> (Option<Vec<PreTok>>, usize) {
    if p + 2 < tokens.len() && tokens[p].is_punct("::") && tokens[p + 1].is_punct("<") {
        let mut q = p + 2;
        let mut angle = 1usize;
        let mut d = 0usize;
        while q < tokens.len() && angle > 0 {
            if Delim::from_open(tokens[q].kind).is_some() {
                d += 1;
            } else if matches!(tokens[q].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
                d = d.saturating_sub(1);
            } else if d == 0 {
                if tokens[q].is_punct("<") {
                    angle += 1;
                } else if tokens[q].is_punct(">") {
                    angle -= 1;
                    if angle == 0 {
                        return (Some(tokens[p + 2..q].to_vec()), q + 1);
                    }
                } else if tokens[q].is_punct(">>") {
                    if angle <= 2 {
                        return (Some(tokens[p + 2..q].to_vec()), q + 1);
                    }
                    angle -= 2;
                }
            }
            q += 1;
        }
    }
    (None, p)
}

/// Check if parenthesized group `tokens[lp..rp_end]` is a range `(a..b)` or `(a..=b)`.
pub(crate) fn is_paren_range(tokens: &[PreTok], lp: usize, rp_end: usize) -> bool {
    if rp_end <= lp + 2 || tokens[lp].kind != PreTokKind::LParen {
        return false;
    }
    let mut d = 0usize;
    for t in &tokens[lp + 1..rp_end - 1] {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && (t.is_punct("..") || t.is_punct("..=")) {
            return true;
        }
    }
    false
}

/// Split a range expression (`a..b`, `a..=b`, optionally wrapped in outer `(...)`) into `(start, end, inclusive)`.
pub(crate) fn split_range_expr(toks: &[PreTok]) -> Option<(Vec<PreTok>, Vec<PreTok>, bool)> {
    let mut s = toks;
    while s.len() >= 2 && s[0].kind == PreTokKind::LParen && skip_balanced_group(s, 0) == s.len() {
        s = &s[1..s.len() - 1];
    }
    let mut d = 0usize;
    for (idx, t) in s.iter().enumerate() {
        if Delim::from_open(t.kind).is_some() {
            d += 1;
        } else if matches!(t.kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            d = d.saturating_sub(1);
        } else if d == 0 && (t.is_punct("..") || t.is_punct("..=")) {
            if idx == 0 || idx + 1 >= s.len() {
                return None;
            }
            return Some((s[..idx].to_vec(), s[idx + 1..].to_vec(), t.is_punct("..=")));
        }
    }
    None
}

/// Strip a single trailing zero-arg method call `.name()` from `toks`, returning the prefix slice.
pub(crate) fn strip_trailing_zero_arg_method<'a>(toks: &'a [PreTok], name: &str) -> Option<&'a [PreTok]> {
    let n = toks.len();
    if n >= 4
        && toks[n - 4].is_punct(".")
        && toks[n - 3].is_ident(name)
        && toks[n - 2].kind == PreTokKind::LParen
        && toks[n - 1].kind == PreTokKind::RParen
    {
        Some(&toks[..n - 4])
    } else {
        None
    }
}

/// Parse a simple iterator source expression (for arguments to `.zip(...)` and `.chain(...)`).
/// Supports ranges (`a..b`, `a..=b`, `(a..b)`), `.iter()`, `.iter_mut()`, `.bytes()`, `.chars()`,
/// `.lines()`, `.split_whitespace()`, `.split(p)`, `.windows(k)`, `.chunks(k)`, `.chunks_mut(k)`,
/// plus optional trailing `.rev()` and `.copied()` / `.cloned()`.
pub(crate) fn parse_simple_iter_src(
    toks: &[PreTok],
    col_kinds: &HashMap<String, &'static str>,
) -> Option<SimpleIterSrc> {
    if toks.is_empty() {
        return None;
    }
    let mut core = toks;
    let mut is_rev = false;
    let mut is_copied = false;
    loop {
        if !is_copied {
            if let Some(p) = strip_trailing_zero_arg_method(core, "copied")
                .or_else(|| strip_trailing_zero_arg_method(core, "cloned"))
            {
                is_copied = true;
                core = p;
                continue;
            }
        }
        if !is_rev {
            if let Some(p) = strip_trailing_zero_arg_method(core, "rev") {
                is_rev = true;
                core = p;
                continue;
            }
        }
        break;
    }

    if let Some((mut gsrc, gend)) = super::gen_iter::try_parse_gen_iter_base(core, 0)
        && gend == core.len()
        && !is_rev
    {
        gsrc.is_copied = is_copied;
        return Some(gsrc);
    }

    if let Some((start_t, end_t, incl)) = split_range_expr(core) {
        let mut src = Vec::new();
        src.push(PreTok::synth(PreTokKind::LParen, "("));
        src.extend(start_t.iter().cloned());
        src.push(PreTok::punct(if incl { "..=" } else { ".." }));
        src.extend(end_t.iter().cloned());
        src.push(PreTok::synth(PreTokKind::RParen, ")"));
        if is_rev {
            src.extend(lex_pre_tokens(".rev()").unwrap());
        }
        return Some(SimpleIterSrc {
            source_toks: src,
            kind: IterBaseKind::Range,
            recv_toks: Vec::new(),
            is_rev,
            is_copied: false,
            range_parts: Some((start_t, end_t, incl)),
            extra_arg: None,
        });
    }

    // Find top-level `.method(args)` at the very end of `core`.
    let n = core.len();
    if n < 4 || core[n - 1].kind != PreTokKind::RParen {
        return None;
    }
    // Locate matching `(` for trailing `)`
    let mut depth = 0usize;
    let mut lp = None;
    for idx in (0..n).rev() {
        if matches!(core[idx].kind, PreTokKind::RParen | PreTokKind::RBracket | PreTokKind::RBrace) {
            depth += 1;
        } else if Delim::from_open(core[idx].kind).is_some() {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                lp = Some(idx);
                break;
            }
        }
    }
    let lp = lp?;
    if lp < 2 || !core[lp - 2].is_punct(".") || core[lp - 1].kind != PreTokKind::Ident {
        return None;
    }
    let mname = core[lp - 1].text.as_str();
    let (raw_bk, arity) = classify_iter_base_method(mname)?;
    let inner = &core[lp + 1..n - 1];
    let argc = if inner.is_empty() { 0 } else { split_iter_call_args(inner).len() };
    if argc != arity {
        return None;
    }
    let recv_toks = core[..lp - 2].to_vec();
    if recv_toks.is_empty() {
        return None;
    }
    let bk = refine_iter_base_kind(raw_bk, &recv_toks, inner, col_kinds);
    if is_rev && !bk.supports_native_rev() {
        return None;
    }
    let mut src = core.to_vec();
    if is_rev {
        src.extend(lex_pre_tokens(".rev()").unwrap());
    }
    let extra_arg = (!inner.is_empty()).then(|| inner.to_vec());
    Some(SimpleIterSrc { source_toks: src, kind: bk, recv_toks, is_rev, is_copied, range_parts: None, extra_arg })
}

/// Try to parse an iterator chain starting at `tokens[start]`.
/// When `want_consumer` is true, requires a terminal consumer (`.sum()`, `.count()`, `.any()`, etc.).
/// When `want_consumer` is false (used for `for x in <chain>`), requires a non-native adapter/driver or BTree iter.
pub(crate) fn try_parse_iter_chain(
    tokens: &[PreTok],
    start: usize,
    want_consumer: bool,
    col_kinds: &HashMap<String, &'static str>,
) -> Option<ParsedIterChain> {
    let n = tokens.len();
    if start >= n {
        return None;
    }
    // Never start mid-postfix (after `.` or `::`) or on a keyword/operator.
    if start > 0 && (tokens[start - 1].is_punct(".") || tokens[start - 1].is_punct("::")) {
        return None;
    }

    let mut base_src: Option<SimpleIterSrc> = None;
    let mut base_end = start;

    if let Some((gsrc, gend)) = super::gen_iter::try_parse_gen_iter_base(tokens, start) {
        base_src = Some(gsrc);
        base_end = gend;
    }

    if base_src.is_none() && tokens[start].kind == PreTokKind::LParen {
        let rp_end = skip_balanced_group(tokens, start);
        if is_paren_range(tokens, start, rp_end) && rp_end < n && tokens[rp_end].is_punct(".") {
            let rp = split_range_expr(&tokens[start..rp_end]);
            base_src = Some(SimpleIterSrc {
                source_toks: tokens[start..rp_end].to_vec(),
                kind: IterBaseKind::Range,
                recv_toks: Vec::new(),
                is_rev: false,
                is_copied: false,
                range_parts: rp,
                extra_arg: None,
            });
            base_end = rp_end;
        }
    }

    if base_src.is_none() {
        // Parse primary expression followed by postfix accesses until a base iterator method is found.
        let mut p = start;
        match tokens[p].kind {
            PreTokKind::LParen | PreTokKind::LBracket => {
                p = skip_balanced_group(tokens, p);
            }
            PreTokKind::String => {
                p += 1;
            }
            PreTokKind::Ident if !is_rust_keyword_or_prim(&tokens[p].text) || tokens[p].is_ident("self") => {
                p += 1;
                while p + 1 < n && tokens[p].is_punct("::") {
                    if tokens[p + 1].is_punct("<") {
                        let (_, np) = parse_opt_turbofish(tokens, p);
                        if np == p {
                            break;
                        }
                        p = np;
                    } else if tokens[p + 1].kind == PreTokKind::Ident {
                        p += 2;
                    } else {
                        break;
                    }
                }
            }
            _ => return None,
        }
        while p < n {
            if tokens[p].kind == PreTokKind::LParen || tokens[p].kind == PreTokKind::LBracket {
                p = skip_balanced_group(tokens, p);
            } else if tokens[p].is_punct(".") && p + 1 < n {
                if tokens[p + 1].kind == PreTokKind::Int {
                    p += 2;
                    continue;
                }
                if tokens[p + 1].kind != PreTokKind::Ident {
                    break;
                }
                let mname = tokens[p + 1].text.as_str();
                let (tf, after_tf) = parse_opt_turbofish(tokens, p + 2);
                if after_tf < n && tokens[after_tf].kind == PreTokKind::LParen {
                    let after_call = skip_balanced_group(tokens, after_tf);
                    if tf.is_none() {
                        if let Some((raw_bk, arity)) = classify_iter_base_method(mname) {
                            let inner = &tokens[after_tf + 1..after_call - 1];
                            let argc = if inner.is_empty() { 0 } else { split_iter_call_args(inner).len() };
                            if argc == arity {
                                let recv_toks = tokens[start..p].to_vec();
                                let bk = refine_iter_base_kind(raw_bk, &recv_toks, inner, col_kinds);
                                let extra_arg = (!inner.is_empty()).then(|| inner.to_vec());
                                base_src = Some(SimpleIterSrc {
                                    source_toks: tokens[start..after_call].to_vec(),
                                    kind: bk,
                                    recv_toks,
                                    is_rev: false,
                                    is_copied: false,
                                    range_parts: None,
                                    extra_arg,
                                });
                                base_end = after_call;
                                break;
                            }
                        }
                    }
                    p = after_call;
                } else {
                    p += 2;
                }
            } else {
                break;
            }
        }
    }

    let mut driver = IterDriver::Single(base_src?);
    let mut cur = base_end;
    let mut adapters: Vec<IterAdapter> = Vec::new();
    let mut consumer: Option<IterConsumer> = None;

    while cur + 2 < n && tokens[cur].is_punct(".") && tokens[cur + 1].kind == PreTokKind::Ident {
        let mname = tokens[cur + 1].text.as_str();
        let (tf, after_tf) = parse_opt_turbofish(tokens, cur + 2);
        if after_tf >= n || tokens[after_tf].kind != PreTokKind::LParen {
            break;
        }
        let after_call = skip_balanced_group(tokens, after_tf);
        let arg_slice = &tokens[after_tf + 1..after_call - 1];
        let parts = if arg_slice.is_empty() { Vec::new() } else { split_iter_call_args(arg_slice) };

        match mname {
            "rev" if tf.is_none() && parts.is_empty() && adapters.is_empty() => {
                if let IterDriver::Single(ref mut s) = driver {
                    if !s.is_rev && s.kind.supports_native_rev() {
                        s.is_rev = true;
                        s.source_toks.extend_from_slice(&tokens[cur..after_call]);
                        cur = after_call;
                        continue;
                    }
                }
                break;
            }
            "zip" if tf.is_none() && parts.len() == 1 => {
                let can_zip_ad =
                    adapters.is_empty() || (adapters.len() == 1 && matches!(adapters[0], IterAdapter::Copied));
                if !can_zip_ad {
                    break;
                }
                let lhs_ok = matches!(&driver, IterDriver::Single(s) if s.supports_zip());
                if !lhs_ok {
                    break;
                }
                let Some(rhs) = parse_simple_iter_src(&parts[0], col_kinds) else {
                    break;
                };
                if !rhs.supports_zip() {
                    break;
                }
                let IterDriver::Single(mut lhs) = driver else { unreachable!() };
                if !adapters.is_empty() {
                    lhs.is_copied = true;
                    adapters.clear();
                }
                driver = IterDriver::Zip(lhs, rhs);
                cur = after_call;
            }
            "chain" if tf.is_none() && parts.len() == 1 => {
                let can_chain_ad =
                    adapters.is_empty() || (adapters.len() == 1 && matches!(adapters[0], IterAdapter::Copied));
                if !can_chain_ad {
                    break;
                }
                if !matches!(driver, IterDriver::Single(_) | IterDriver::Chain(_)) {
                    break;
                }
                let Some(rhs) = parse_simple_iter_src(&parts[0], col_kinds) else {
                    break;
                };
                if rhs.is_copied && adapters.is_empty() {
                    adapters.push(IterAdapter::Copied);
                }
                driver = match driver {
                    IterDriver::Single(lhs) => IterDriver::Chain(vec![lhs, rhs]),
                    IterDriver::Chain(mut v) => {
                        v.push(rhs);
                        IterDriver::Chain(v)
                    }
                    _ => unreachable!(),
                };
                cur = after_call;
            }
            "copied" | "cloned" if tf.is_none() && parts.is_empty() => {
                adapters.push(IterAdapter::Copied);
                cur = after_call;
            }
            "enumerate" if tf.is_none() && parts.is_empty() => {
                adapters.push(IterAdapter::Enumerate);
                cur = after_call;
            }
            "skip" if tf.is_none() && parts.len() == 1 => {
                adapters.push(IterAdapter::Skip(parts[0].clone()));
                cur = after_call;
            }
            "take" if tf.is_none() && parts.len() == 1 => {
                adapters.push(IterAdapter::Take(parts[0].clone()));
                cur = after_call;
            }
            "take_while" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::TakeWhile(cl));
                cur = after_call;
            }
            "skip_while" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::SkipWhile(cl));
                cur = after_call;
            }
            "inspect" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::Inspect(cl));
                cur = after_call;
            }
            "scan" if tf.is_none() && parts.len() == 2 => {
                let cl = parse_iter_closure(&parts[1])?;
                if cl.params.len() != 2 {
                    return None;
                }
                adapters.push(IterAdapter::Scan(parts[0].clone(), cl));
                cur = after_call;
            }
            "step_by" if tf.is_none() && parts.len() == 1 => {
                adapters.push(IterAdapter::StepBy(parts[0].clone()));
                cur = after_call;
            }
            "filter" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::Filter(cl));
                cur = after_call;
            }
            "map" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::Map(cl));
                cur = after_call;
            }
            "filter_map" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::FilterMap(cl));
                cur = after_call;
            }
            "map_while" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::MapWhile(cl));
                cur = after_call;
            }
            "cycle" if tf.is_none() && parts.is_empty() => {
                let can_cycle = driver.supports_cycle()
                    && adapters.iter().all(|a| matches!(a, IterAdapter::Copied | IterAdapter::Map(_)));
                if !can_cycle {
                    break;
                }
                driver = IterDriver::Cycled(Box::new(driver));
                cur = after_call;
            }
            "flat_map" if tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                adapters.push(IterAdapter::FlatMap(cl));
                cur = after_call;
            }
            "flatten" if tf.is_none() && parts.is_empty() => {
                adapters.push(IterAdapter::Flatten);
                cur = after_call;
            }
            "sum" if want_consumer && parts.is_empty() => {
                consumer = Some(IterConsumer::Sum(tf));
                cur = after_call;
                break;
            }
            "product" if want_consumer && parts.is_empty() => {
                consumer = Some(IterConsumer::Product(tf));
                cur = after_call;
                break;
            }
            "count" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Count);
                cur = after_call;
                break;
            }
            "any" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::Any(cl));
                cur = after_call;
                break;
            }
            "all" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::All(cl));
                cur = after_call;
                break;
            }
            "position" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::Position(cl));
                cur = after_call;
                break;
            }
            "rposition" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::RPosition(cl));
                cur = after_call;
                break;
            }
            "find" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::Find(cl));
                cur = after_call;
                break;
            }
            "rfind" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::RFind(cl));
                cur = after_call;
                break;
            }
            "find_map" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::FindMap(cl));
                cur = after_call;
                break;
            }
            "fold" if want_consumer && tf.is_none() && parts.len() == 2 => {
                let cl = parse_iter_closure(&parts[1])?;
                if cl.params.len() != 2 {
                    return None;
                }
                consumer = Some(IterConsumer::Fold(parts[0].clone(), cl));
                cur = after_call;
                break;
            }
            "try_fold" if want_consumer && tf.is_none() && parts.len() == 2 => {
                let cl = parse_iter_closure(&parts[1])?;
                if cl.params.len() != 2 {
                    return None;
                }
                consumer = Some(IterConsumer::TryFold(parts[0].clone(), cl));
                cur = after_call;
                break;
            }
            "try_for_each" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::TryForEach(cl));
                cur = after_call;
                break;
            }
            "reduce" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 2 {
                    return None;
                }
                consumer = Some(IterConsumer::Reduce(cl));
                cur = after_call;
                break;
            }
            "partition" if want_consumer && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::Partition(tf, cl));
                cur = after_call;
                break;
            }
            "unzip" if want_consumer && parts.is_empty() => {
                consumer = Some(IterConsumer::Unzip(tf));
                cur = after_call;
                break;
            }
            "for_each" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::ForEach(cl));
                cur = after_call;
                break;
            }
            "collect" if want_consumer && parts.is_empty() => {
                consumer = Some(IterConsumer::Collect(tf));
                cur = after_call;
                break;
            }
            "min" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Min);
                cur = after_call;
                break;
            }
            "max" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Max);
                cur = after_call;
                break;
            }
            "min_by" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 2 {
                    return None;
                }
                consumer = Some(IterConsumer::MinBy(cl));
                cur = after_call;
                break;
            }
            "max_by" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 2 {
                    return None;
                }
                consumer = Some(IterConsumer::MaxBy(cl));
                cur = after_call;
                break;
            }
            "min_by_key" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::MinByKey(cl));
                cur = after_call;
                break;
            }
            "max_by_key" if want_consumer && tf.is_none() && parts.len() == 1 => {
                let cl = parse_iter_closure(&parts[0])?;
                if cl.params.len() != 1 {
                    return None;
                }
                consumer = Some(IterConsumer::MaxByKey(cl));
                cur = after_call;
                break;
            }
            "nth" if want_consumer && tf.is_none() && parts.len() == 1 => {
                consumer = Some(IterConsumer::Nth(parts[0].clone()));
                cur = after_call;
                break;
            }
            "last" if want_consumer && tf.is_none() && parts.is_empty() => {
                consumer = Some(IterConsumer::Last);
                cur = after_call;
                break;
            }
            m if want_consumer
                && tf.is_none()
                && parts.len() == 1
                && let Some(ck) = super::cmp_ext::IterCmpKind::from_method(m) =>
            {
                consumer = Some(IterConsumer::IterCmp(ck, parts[0].clone()));
                cur = after_call;
                break;
            }
            _ => break,
        }
    }

    if want_consumer {
        consumer.as_ref()?;
    } else if let IterDriver::Single(ref s) = driver {
        if !s.kind.is_desugared_src()
            && (adapters.is_empty() || (adapters.len() == 1 && matches!(adapters[0], IterAdapter::Enumerate)))
        {
            // Pure `base.enumerate()` (or plain `base`) is handled natively by `frontend.metal`!
            return None;
        }
    }

    Some(ParsedIterChain { end: cur, driver, adapters, consumer })
}
