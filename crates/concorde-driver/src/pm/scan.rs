//! Strictly sound static scanner for plain `#[proc_macro*]` declarations in proc-macro crate roots: avoids blocking on
//! the host build's front end (`list_ms`: `300+ ms -> ~1-4 ms`) when every served crate declares its macros directly at
//! root level (with optional `#[cfg(...)]`). Falls back conservatively (`None`) on any active top-level macro call,
//! unknown outer attribute macro, `#[cfg_attr(..., proc_macro*)]`, or unparseable `#[cfg(...)]`.

use crate::libs::Graph;
use concorde_expand::procmacro::{ATTR, BANG, DERIVE, PmDecl};

/// Scans every proc-macro crate in `pms`; returns `Some(decls)` in exact `(slot, source)` order or `None` to fall back
/// to the host build's front-end macro list.
pub(super) fn scan_decls(graph: &Graph, pms: &[usize]) -> Option<Vec<(u32, PmDecl)>> {
    if pms.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for (j, &i) in pms.iter().enumerate() {
        let m = &graph.libs[i];
        let src = std::fs::read_to_string(&m.root).ok()?;
        let deps: Vec<&str> = graph.deps[i]
            .iter()
            .flat_map(|(alias, d)| [alias.as_str(), graph.libs[*d].name.as_str()])
            .collect();
        let found = scan_crate(&src, &m.cfgs, &deps)?;
        if found.is_empty() {
            return None;
        }
        for (kind, name, attrs) in found {
            let index = out.len() as u32;
            out.push((j as u32, PmDecl { name, kind, index, attrs }));
        }
    }
    Some(out)
}

enum PmAttr {
    Bang,
    Attr,
    Derive(String, Vec<String>),
    ProcMacroHack,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_harmless_outer_attr(head: &str) -> bool {
    matches!(
        head,
        "allow" | "warn" | "deny" | "forbid" | "expect" | "doc" | "inline" | "must_use" | "deprecated" | "cold"
            | "track_caller" | "automatically_derived" | "no_mangle" | "export_name" | "link_name" | "repr" | "derive"
            | "test" | "ignore" | "should_panic" | "macro_export" | "macro_use" | "path" | "non_exhaustive" | "default"
            | "coverage" | "used" | "link_section" | "no_builtins" | "optimize" | "target_feature" | "instruction_set"
            | "align" | "naked" | "clippy" | "rustfmt" | "diagnostic" | "allow_internal_unstable"
    )
}

fn skip_ws_and_comments(src: &str, mut i: usize) -> usize {
    let b = src.as_bytes();
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            i = src[i..].find('\n').map_or(b.len(), |k| i + k + 1);
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut depth = 1usize;
            i += 2;
            while i + 1 < b.len() && depth > 0 {
                if b[i] == b'/' && b[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                return b.len();
            }
        } else {
            break;
        }
    }
    i
}

fn skip_quoted_str(b: &[u8], mut i: usize) -> Option<usize> {
    i += 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i = i.checked_add(2)?,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// If `i` begins a string, raw string, or char/byte literal, returns `Ok(Some(after))`; returns `Err(())` on an
/// unterminated string literal so callers bail out cleanly.
fn try_skip_lit(src: &str, i: usize) -> Result<Option<usize>, ()> {
    let b = src.as_bytes();
    if b[i] == b'"' {
        return skip_quoted_str(b, i).map(Some).ok_or(());
    }
    if matches!(b[i], b'b' | b'c') && b.get(i + 1) == Some(&b'"') {
        return skip_quoted_str(b, i + 1).map(Some).ok_or(());
    }
    if let Some(r_pos) = match (b.get(i), b.get(i + 1)) {
        (Some(b'r'), _) => Some(i),
        (Some(b'b' | b'c'), Some(b'r')) => Some(i + 1),
        _ => None,
    } {
        let mut j = r_pos + 1;
        while b.get(j) == Some(&b'#') {
            j += 1;
        }
        if b.get(j) == Some(&b'"') {
            let hashes = j - (r_pos + 1);
            let mut k = j + 1;
            while k < b.len() {
                if b[k] == b'"' && b.get(k + 1..k + 1 + hashes).is_some_and(|s| s.iter().all(|&c| c == b'#')) {
                    return Ok(Some(k + 1 + hashes));
                }
                k += 1;
            }
            return Err(());
        }
    }
    if let Some(q) = match (b.get(i), b.get(i + 1)) {
        (Some(b'b'), Some(b'\'')) => Some(i + 1),
        (Some(b'\''), _) => Some(i),
        _ => None,
    } && let Some(&next) = b.get(q + 1)
    {
        if next == b'\\' {
            let mut k = (q + 2 + usize::from(q + 2 < b.len())).min(b.len());
            while k < b.len() {
                if b[k] == b'\'' {
                    return Ok(Some(k + 1));
                }
                k += 1;
            }
            return Err(());
        }
        if let Some(ch) = src[q + 1..].chars().next() {
            let end = q + 1 + ch.len_utf8();
            if b.get(end) == Some(&b'\'') {
                return Ok(Some(end + 1));
            }
        }
    }
    Ok(None)
}

fn skip_delim(src: &str, open: usize) -> Option<(usize, usize, usize)> {
    let b = src.as_bytes();
    let (open_ch, close_ch) = match *b.get(open)? {
        b'(' => (b'(', b')'),
        b'[' => (b'[', b']'),
        b'{' => (b'{', b'}'),
        _ => return None,
    };
    let (mut depth, mut i) = (1usize, open + 1);
    while i < b.len() {
        i = skip_ws_and_comments(src, i);
        if i >= b.len() {
            break;
        }
        if let Some(after) = try_skip_lit(src, i).ok()? {
            i = after;
            continue;
        }
        if b[i] == open_ch {
            depth += 1;
        } else if b[i] == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some((open + 1, i, i + 1));
            }
        } else if is_ident_start(b[i]) {
            i += 1;
            while i < b.len() && is_ident_cont(b[i]) {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    None
}

fn skip_macro_body(src: &str, open: usize) -> Option<usize> {
    let b = src.as_bytes();
    let open_ch = *b.get(open)?;
    let (_, _, mut after) = skip_delim(src, open)?;
    if open_ch != b'{' {
        after = skip_ws_and_comments(src, after);
        if b.get(after) == Some(&b';') {
            after += 1;
        }
    }
    Some(after)
}

fn read_ident(src: &str, i: usize) -> Option<(&str, usize)> {
    let b = src.as_bytes();
    let start = if b.get(i) == Some(&b'r') && b.get(i + 1) == Some(&b'#') && b.get(i + 2).is_some_and(|&c| is_ident_start(c)) {
        i + 2
    } else if b.get(i).is_some_and(|&c| is_ident_start(c)) {
        i
    } else {
        return None;
    };
    let mut end = start + 1;
    while end < b.len() && is_ident_cont(b[end]) {
        end += 1;
    }
    Some((&src[start..end], end))
}

fn parse_derive_args(args: &str) -> Option<(String, Vec<String>)> {
    let b = args.as_bytes();
    let (derive_name, mut i) = read_ident(args, skip_ws_and_comments(args, 0))?;
    i = skip_ws_and_comments(args, i);
    if i == b.len() {
        return Some((derive_name.to_string(), vec![]));
    }
    if b[i] != b',' {
        return None;
    }
    i = skip_ws_and_comments(args, i + 1);
    if i == b.len() {
        return Some((derive_name.to_string(), vec![]));
    }
    let (kw, next) = read_ident(args, i)?;
    if kw != "attributes" {
        return None;
    }
    i = skip_ws_and_comments(args, next);
    if b.get(i) != Some(&b'(') {
        return None;
    }
    let (alo, ahi, after) = skip_delim(args, i)?;
    let inner = &args[alo..ahi];
    let mut helpers = Vec::new();
    let mut k = skip_ws_and_comments(inner, 0);
    while k < inner.len() {
        let (h, nk) = read_ident(inner, k)?;
        helpers.push(h.to_string());
        k = skip_ws_and_comments(inner, nk);
        if k < inner.len() {
            if inner.as_bytes()[k] != b',' {
                return None;
            }
            k = skip_ws_and_comments(inner, k + 1);
        }
    }
    let mut tail = skip_ws_and_comments(args, after);
    if b.get(tail) == Some(&b',') {
        tail = skip_ws_and_comments(args, tail + 1);
    }
    (tail == b.len()).then(|| (derive_name.to_string(), helpers))
}

/// Splits `s` on top-level commas (skipping balanced `()`/`[]`/`{}`, strings, and comments).
fn split_top_commas(s: &str) -> Option<Vec<&str>> {
    let b = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        i = skip_ws_and_comments(s, i);
        if i >= b.len() {
            break;
        }
        if let Some(after) = try_skip_lit(s, i).ok()? {
            i = after;
            continue;
        }
        match b[i] {
            b',' => {
                let piece = s[start..i].trim();
                if !piece.is_empty() {
                    parts.push(piece);
                }
                i += 1;
                start = i;
            }
            b'(' | b'[' | b'{' => i = skip_delim(s, i)?.2,
            c if is_ident_start(c) => {
                i += 1;
                while i < b.len() && is_ident_cont(b[i]) {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    Some(parts)
}

#[allow(clippy::too_many_arguments)]
fn process_outer_attr(
    attr_text: &str,
    cfgs_with_pm: &[String],
    has_pm_hack: bool,
    has_darling: bool,
    pending_pm: &mut Vec<PmAttr>,
    cfg_enabled: &mut bool,
    seen_darling_attr: &mut bool,
    depth: u8,
) -> Option<()> {
    if depth > 8 {
        return None;
    }
    let attr_text = attr_text.trim();
    let (head, mut a_pos) = read_ident(attr_text, skip_ws_and_comments(attr_text, 0))?;
    a_pos = skip_ws_and_comments(attr_text, a_pos);
    let is_path = attr_text.as_bytes().get(a_pos..a_pos + 2) == Some(b"::");
    match head {
        "proc_macro" if !is_path && a_pos == attr_text.len() => pending_pm.push(PmAttr::Bang),
        "proc_macro_attribute" if !is_path && a_pos == attr_text.len() => pending_pm.push(PmAttr::Attr),
        "proc_macro_derive" if !is_path && attr_text.as_bytes().get(a_pos) == Some(&b'(') => {
            let (dlo, dhi, dafter) = skip_delim(attr_text, a_pos)?;
            if skip_ws_and_comments(attr_text, dafter) != attr_text.len() {
                return None;
            }
            let (name, helpers) = parse_derive_args(&attr_text[dlo..dhi])?;
            pending_pm.push(PmAttr::Derive(name, helpers));
        }
        "proc_macro_hack" if has_pm_hack => {
            let ok = if !is_path {
                a_pos == attr_text.len()
            } else if let Some((seg2, end2)) = read_ident(attr_text, skip_ws_and_comments(attr_text, a_pos + 2)) {
                seg2 == "proc_macro_hack" && skip_ws_and_comments(attr_text, end2) == attr_text.len()
            } else {
                false
            };
            if !ok {
                return None;
            }
            pending_pm.push(PmAttr::ProcMacroHack);
        }
        "darling" if has_darling && !is_path => *seen_darling_attr = true,
        "cfg" if !is_path && attr_text.as_bytes().get(a_pos) == Some(&b'(') => {
            let (clo, chi, cafter) = skip_delim(attr_text, a_pos)?;
            if skip_ws_and_comments(attr_text, cafter) != attr_text.len() {
                return None;
            }
            *cfg_enabled &= crate::cfgtext::eval_cfg(
                &attr_text[clo..chi],
                cfgs_with_pm,
                concorde_load::TargetSpec::HOST,
            )?;
        }
        "cfg_attr" if !is_path && attr_text.as_bytes().get(a_pos) == Some(&b'(') => {
            let (clo, chi, cafter) = skip_delim(attr_text, a_pos)?;
            if skip_ws_and_comments(attr_text, cafter) != attr_text.len() {
                return None;
            }
            let parts = split_top_commas(&attr_text[clo..chi])?;
            let (pred, rest) = parts.split_first()?;
            if crate::cfgtext::eval_cfg(pred, cfgs_with_pm, concorde_load::TargetSpec::HOST)? {
                for inner in rest {
                    process_outer_attr(
                        inner,
                        cfgs_with_pm,
                        has_pm_hack,
                        has_darling,
                        pending_pm,
                        cfg_enabled,
                        seen_darling_attr,
                        depth + 1,
                    )?;
                }
            }
        }
        h if is_harmless_outer_attr(h) || h.starts_with("rustc_") => {}
        _ => return None,
    }
    Some(())
}

/// Parses `synstructure::decl_derive!([DeriveName [, attributes(a, b, ...)]] => ...)`.
fn parse_decl_derive_body(body: &str) -> Option<(String, Vec<String>)> {
    let i = skip_ws_and_comments(body, 0);
    if body.as_bytes().get(i) != Some(&b'[') {
        return None;
    }
    let (blo, bhi, after) = skip_delim(body, i)?;
    let arrow = skip_ws_and_comments(body, after);
    if body.as_bytes().get(arrow..arrow + 2) != Some(b"=>") {
        return None;
    }
    parse_derive_args(&body[blo..bhi])
}

pub(super) fn scan_crate(src: &str, cfgs: &[String], deps: &[&str]) -> Option<Vec<(u8, String, Vec<String>)>> {
    let b = src.as_bytes();
    let mut i = if src.starts_with("#!") && !src[2..].trim_start().starts_with('[') {
        src.find('\n').unwrap_or(b.len())
    } else {
        0
    };
    let mut cfgs_with_pm = cfgs.to_vec();
    if !cfgs_with_pm.iter().any(|c| c == "proc_macro") {
        cfgs_with_pm.push("proc_macro".into());
    }
    let has_synstructure = deps.contains(&"synstructure");
    let has_pm_hack = deps.contains(&"proc_macro_hack");
    let has_darling = deps.contains(&"darling");
    // `concorde-expand` collects `#[proc_macro*]` fns in ascending arena node order: round-0 root items first, then
    // `macro_rules!` expansions (`decl_derive!`), then proc-macro attribute expansions (`#[proc_macro_hack]`).
    let (mut out, mut macro_out, mut pm_out) = (Vec::new(), Vec::new(), Vec::new());
    let (mut pending_pm, mut cfg_enabled, mut seen_darling_attr) = (Vec::new(), true, false);

    while i < b.len() {
        i = skip_ws_and_comments(src, i);
        if i >= b.len() {
            break;
        }
        if b[i] == b'#' {
            let mut j = skip_ws_and_comments(src, i + 1);
            let inner = if b.get(j) == Some(&b'!') {
                j = skip_ws_and_comments(src, j + 1);
                true
            } else {
                false
            };
            if b.get(j) != Some(&b'[') {
                return None;
            }
            let (alo, ahi, after) = skip_delim(src, j)?;
            i = after;
            if inner {
                continue;
            }
            process_outer_attr(
                &src[alo..ahi],
                &cfgs_with_pm,
                has_pm_hack,
                has_darling,
                &mut pending_pm,
                &mut cfg_enabled,
                &mut seen_darling_attr,
                0,
            )?;
            continue;
        }
        if b[i] == b';' {
            pending_pm.clear();
            cfg_enabled = true;
            seen_darling_attr = false;
            i += 1;
            continue;
        }
        let (mut is_pub_plain, mut has_vis) = (false, false);
        let (mut kw, mut pos) = read_ident(src, i)?;
        if kw == "pub" {
            has_vis = true;
            pos = skip_ws_and_comments(src, pos);
            if b.get(pos) == Some(&b'(') {
                pos = skip_ws_and_comments(src, skip_delim(src, pos)?.2);
            } else {
                is_pub_plain = true;
            }
            (kw, pos) = read_ident(src, pos)?;
        }
        let mut has_qual = false;
        while matches!(kw, "unsafe" | "async" | "default" | "const") {
            let p2 = skip_ws_and_comments(src, pos);
            if let Some((nkw, npos)) = read_ident(src, p2) {
                if kw == "const" && !matches!(nkw, "fn" | "unsafe") {
                    break;
                }
                has_qual = true;
                (kw, pos) = (nkw, npos);
            } else {
                break;
            }
        }
        let mut peek = skip_ws_and_comments(src, pos);
        if !has_vis && !has_qual {
            if kw == "macro_rules" && b.get(peek) == Some(&b'!') {
                if !pending_pm.is_empty() || seen_darling_attr {
                    return None;
                }
                let (_, p) = read_ident(src, skip_ws_and_comments(src, peek + 1))?;
                i = skip_macro_body(src, skip_ws_and_comments(src, p))?;
                cfg_enabled = true;
                continue;
            }
            let mut mpos = peek;
            let mut segs: Vec<&str> = vec![kw];
            while b.get(mpos..mpos + 2) == Some(b"::") {
                let (seg, np) = read_ident(src, skip_ws_and_comments(src, mpos + 2))?;
                segs.push(seg);
                mpos = skip_ws_and_comments(src, np);
            }
            if b.get(mpos) == Some(&b'!') {
                if !pending_pm.is_empty() || seen_darling_attr {
                    return None;
                }
                let open = skip_ws_and_comments(src, mpos + 1);
                let is_decl_derive = has_synstructure
                    && matches!(segs.as_slice(), ["decl_derive"] | ["synstructure", "decl_derive"]);
                if is_decl_derive {
                    let (mlo, mhi, _) = skip_delim(src, open)?;
                    let (name, helpers) = parse_decl_derive_body(&src[mlo..mhi])?;
                    if cfg_enabled {
                        macro_out.push((DERIVE, name, helpers));
                    }
                    i = skip_macro_body(src, open)?;
                    cfg_enabled = true;
                    continue;
                }
                if cfg_enabled {
                    return None;
                }
                i = skip_macro_body(src, open)?;
                cfg_enabled = true;
                continue;
            }
        }
        if seen_darling_attr {
            if !matches!(kw, "struct" | "enum") {
                return None;
            }
            seen_darling_attr = false;
        }
        if kw == "fn" {
            let (fn_name, fn_after) = read_ident(src, skip_ws_and_comments(src, pos))?;
            if !pending_pm.is_empty() {
                if cfg_enabled {
                    if !is_pub_plain {
                        return None;
                    }
                    for attr in pending_pm.drain(..) {
                        match attr {
                            PmAttr::Bang => out.push((BANG, fn_name.to_string(), vec![])),
                            PmAttr::Attr => out.push((ATTR, fn_name.to_string(), vec![])),
                            PmAttr::Derive(name, helpers) => out.push((DERIVE, name, helpers)),
                            PmAttr::ProcMacroHack => {
                                pm_out.push((DERIVE, format!("_proc_macro_hack_{fn_name}"), vec![]));
                                pm_out.push((BANG, format!("proc_macro_hack_{fn_name}"), vec![]));
                            }
                        }
                    }
                } else {
                    pending_pm.clear();
                }
            }
            peek = fn_after;
        } else if !pending_pm.is_empty() {
            return None;
        }
        cfg_enabled = true;
        let needs_semi = matches!(kw, "use" | "const" | "static" | "type");
        let (mut p, mut after_eq) = (peek, false);
        loop {
            p = skip_ws_and_comments(src, p);
            if p >= b.len() {
                return None;
            }
            if let Some(after) = try_skip_lit(src, p).ok()? {
                p = after;
                after_eq = false;
                continue;
            }
            match b[p] {
                b';' => {
                    i = p + 1;
                    break;
                }
                b'(' | b'[' => {
                    p = skip_delim(src, p)?.2;
                    after_eq = false;
                }
                b'{' => {
                    let after = skip_delim(src, p)?.2;
                    if needs_semi || after_eq {
                        p = after;
                        after_eq = false;
                    } else {
                        i = after;
                        break;
                    }
                }
                b'=' => {
                    after_eq = true;
                    p += 1;
                }
                c if is_ident_start(c) => {
                    p += 1;
                    while p < b.len() && is_ident_cont(b[p]) {
                        p += 1;
                    }
                    after_eq = false;
                }
                _ => {
                    after_eq = false;
                    p += 1;
                }
            }
        }
    }
    out.extend(macro_out);
    out.extend(pm_out);
    Some(out)
}
