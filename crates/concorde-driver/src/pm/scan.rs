//! Strictly sound static scanner for `#[proc_macro*]` declarations in proc-macro crate roots: avoids blocking on the
//! host build's front end (`list_ms`: `300-450 ms -> ~2-5 ms`) when every served crate declares its macros directly or
//! via local / immediate-dep `macro_rules!` (expanded via `concorde_expand`'s real `macro_rules!` engine). Falls back
//! conservatively (`None`) on any unresolved top-level macro call, unknown outer attribute macro, or unparseable `cfg`.

use crate::libs::Graph;
use concorde_expand::procmacro::{ATTR, BANG, DERIVE, PmDecl};
use std::collections::HashMap;
use std::path::Path;

struct DepInfo<'a> {
    alias: &'a str,
    name: &'a str,
    root: &'a Path,
    edition: u16,
    cfgs: &'a [String],
}

/// Scans every proc-macro crate in `pms`; returns `Some(decls)` in exact `(slot, arena)` order or `None` to fall back
/// to the host build's front-end macro list.
pub(super) fn scan_decls(graph: &Graph, pms: &[usize]) -> Option<Vec<(u32, PmDecl)>> {
    if pms.is_empty() {
        return None;
    }
    let log = std::env::var_os("CONCORDE_PM_LOG").is_some();
    let mut out = Vec::new();
    for (j, &i) in pms.iter().enumerate() {
        let m = &graph.libs[i];
        let Some(src) = std::fs::read_to_string(&m.root).ok() else {
            if log {
                eprintln!("[pm-scan] bail on {} (unreadable root {})", m.name, m.root.display());
            }
            return None;
        };
        let deps: Vec<DepInfo<'_>> = graph.deps[i]
            .iter()
            .map(|(alias, d)| {
                let dm = &graph.libs[*d];
                DepInfo { alias: alias.as_str(), name: dm.name.as_str(), root: &dm.root, edition: dm.edition, cfgs: &dm.cfgs }
            })
            .collect();
        let Some(found) = scan_crate_with_deps(&src, &m.cfgs, m.edition, &deps) else {
            if log {
                eprintln!("[pm-scan] bail on {} ({})", m.name, m.root.display());
            }
            return None;
        };
        if found.is_empty() {
            if log {
                eprintln!("[pm-scan] bail on {} (0 macros found)", m.name);
            }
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

type DeclTuple = (u8, String, Vec<String>);

#[derive(Clone, Copy)]
struct ScanCaps {
    synstructure: bool,
    pm_hack: bool,
    darling: bool,
    attribute_derive: bool,
    pm_error: bool,
    unsynn: bool,
}

impl ScanCaps {
    fn from_names(mut has: impl FnMut(&str) -> bool) -> Self {
        ScanCaps {
            synstructure: has("synstructure"),
            pm_hack: has("proc_macro_hack"),
            darling: has("darling"),
            attribute_derive: has("attribute_derive"),
            pm_error: has("proc_macro_error") || has("proc_macro_error2"),
            unsynn: has("unsynn"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_outer_attr(
    attr_text: &str,
    cfgs_with_pm: &[String],
    caps: ScanCaps,
    pending_pm: &mut Vec<PmAttr>,
    cfg_enabled: &mut bool,
    seen_struct_helper_attr: &mut bool,
    seen_pm_wrapper_attr: &mut bool,
    depth: u8,
) -> Option<()> {
    if depth > 8 {
        return None;
    }
    let mut attr_text = attr_text.trim();
    if let Some(rest) = attr_text.strip_prefix("::") {
        attr_text = rest.trim_start();
    }
    let (head, mut a_pos) = read_ident(attr_text, skip_ws_and_comments(attr_text, 0))?;
    a_pos = skip_ws_and_comments(attr_text, a_pos);
    let is_path = attr_text.as_bytes().get(a_pos..a_pos + 2) == Some(b"::");
    if is_path && matches!(head, "core" | "std") {
        // Built-in prelude attributes written as `#[::core::prelude::v1::derive(...)]` etc.
        let mut seg_pos = a_pos;
        let mut last = head;
        while attr_text.as_bytes().get(seg_pos..seg_pos + 2) == Some(b"::") {
            let (seg, np) = read_ident(attr_text, skip_ws_and_comments(attr_text, seg_pos + 2))?;
            last = seg;
            seg_pos = skip_ws_and_comments(attr_text, np);
        }
        if is_harmless_outer_attr(last) {
            return Some(());
        }
    }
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
        "proc_macro_hack" if caps.pm_hack => {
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
        "darling" if caps.darling && !is_path => *seen_struct_helper_attr = true,
        "attribute" if caps.attribute_derive && !is_path => *seen_struct_helper_attr = true,
        "proc_macro_error" | "proc_macro_error2" if caps.pm_error => {
            let ok = if !is_path {
                head == "proc_macro_error" && a_pos == attr_text.len()
            } else if let Some((seg2, end2)) = read_ident(attr_text, skip_ws_and_comments(attr_text, a_pos + 2)) {
                seg2 == "proc_macro_error" && skip_ws_and_comments(attr_text, end2) == attr_text.len()
            } else {
                false
            };
            if !ok {
                return None;
            }
            *seen_pm_wrapper_attr = true;
        }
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
                        caps,
                        pending_pm,
                        cfg_enabled,
                        seen_struct_helper_attr,
                        seen_pm_wrapper_attr,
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

/// Skips one Rust item starting at `peek` (after its leading keyword `kw`), returning the byte offset immediately
/// after the item (`;` or closing `}`).
fn skip_item_tail(src: &str, kw: &str, peek: usize) -> Option<usize> {
    let b = src.as_bytes();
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
            b';' => return Some(p + 1),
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
                    return Some(after);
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

/// Finds an active `#[macro_export] macro_rules! <target> { ... }` definition in a dependency crate's root file.
fn find_exported_macro_rules(src: &str, cfgs: &[String], target: &str) -> Option<String> {
    let b = src.as_bytes();
    let mut i = if src.starts_with("#!") && !src[2..].trim_start().starts_with('[') {
        src.find('\n').unwrap_or(b.len())
    } else {
        0
    };
    let (mut exported, mut cfg_enabled) = (false, true);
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
            let attr = src[alo..ahi].trim();
            if let Some((head, ap)) = read_ident(attr, skip_ws_and_comments(attr, 0)) {
                let ap = skip_ws_and_comments(attr, ap);
                if head == "macro_export" {
                    exported = true;
                } else if head == "cfg" && attr.as_bytes().get(ap) == Some(&b'(') {
                    if let Some((clo, chi, cafter)) = skip_delim(attr, ap)
                        && skip_ws_and_comments(attr, cafter) == attr.len()
                    {
                        cfg_enabled &= crate::cfgtext::eval_cfg(
                            &attr[clo..chi],
                            cfgs,
                            concorde_load::TargetSpec::HOST,
                        )
                        .unwrap_or(false);
                    } else {
                        cfg_enabled = false;
                    }
                }
            }
            continue;
        }
        if b[i] == b';' {
            exported = false;
            cfg_enabled = true;
            i += 1;
            continue;
        }
        let (mut kw, mut pos) = read_ident(src, i)?;
        let mut has_vis = false;
        if kw == "pub" {
            has_vis = true;
            pos = skip_ws_and_comments(src, pos);
            if b.get(pos) == Some(&b'(') {
                pos = skip_ws_and_comments(src, skip_delim(src, pos)?.2);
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
        let peek = skip_ws_and_comments(src, pos);
        if !has_vis && !has_qual && kw == "macro_rules" && b.get(peek) == Some(&b'!') {
            let (name, p) = read_ident(src, skip_ws_and_comments(src, peek + 1))?;
            let open = skip_ws_and_comments(src, p);
            if exported && cfg_enabled && name == target {
                let (mlo, mhi, _) = skip_delim(src, open)?;
                return Some(src[mlo..mhi].to_string());
            }
            i = skip_macro_body(src, open)?;
            exported = false;
            cfg_enabled = true;
            continue;
        }
        if !has_vis && !has_qual {
            let mut mpos = peek;
            while b.get(mpos..mpos + 2) == Some(b"::") {
                let (_, np) = read_ident(src, skip_ws_and_comments(src, mpos + 2))?;
                mpos = skip_ws_and_comments(src, np);
            }
            if b.get(mpos) == Some(&b'!') {
                i = skip_macro_body(src, skip_ws_and_comments(src, mpos + 1))?;
                exported = false;
                cfg_enabled = true;
                continue;
            }
        }
        exported = false;
        cfg_enabled = true;
        i = skip_item_tail(src, kw, peek)?;
    }
    None
}

/// Expands a batch of `macro_rules!` calls in a single lex + compile + expand pass using `concorde_expand`'s real
/// `macro_rules!` engine (`compile_macro` + `expand_rules` + `tokens_to_string`).
fn expand_macro_calls(defs: &[(String, u16)], calls: &[(usize, String)]) -> Option<Vec<String>> {
    use concorde_expand::compile::{CF_EXPR_2021, CF_PAT_PARAM, Env, Rules, compile_macro};
    use concorde_expand::expand::expand_rules;
    use concorde_expand::matcher::{MatchCaps, MatchScratch};
    use concorde_expand::print::tokens_to_string;
    use concorde_expand::program::{MK_RULES, Program};
    use concorde_expand::tok::{Source, Symbols, Toks, group_end, kind};
    use concorde_lex::cpu::CpuLexer;

    thread_local! {
        static LEXER: std::cell::RefCell<CpuLexer> =
            std::cell::RefCell::new(CpuLexer::with_arena_records(1, 1 << 15));
    }

    let mut buf = String::new();
    for (body, _) in defs {
        buf.push_str("{ ");
        buf.push_str(body);
        buf.push_str(" }\n");
    }
    for (_, args) in calls {
        buf.push_str("{ ");
        buf.push_str(args);
        buf.push_str(" }\n");
    }
    let bytes = buf.into_bytes();
    let fs = [0u32, bytes.len() as u32];
    let out = LEXER.with(|cell| match cell.try_borrow_mut() {
        Ok(lexer) => lexer.lex_blocking(&bytes, &fs).ok(),
        Err(_) => CpuLexer::with_arena_records(1, 1 << 15).lex_blocking(&bytes, &fs).ok(),
    })?;
    let mut toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    let src = Source::new(bytes);

    let n = toks.len();
    let total_groups = defs.len() + calls.len();
    let mut groups = Vec::with_capacity(total_groups);
    let mut pos = 0;
    while pos < n {
        if toks.kind[pos] != kind::OPEN_BRACE {
            return None;
        }
        let close = group_end(&toks.view(), pos, n);
        if close >= n {
            return None;
        }
        groups.push((pos + 1, close));
        pos = close + 1;
    }
    if groups.len() != total_groups {
        return None;
    }

    let mut prog = Program::default();
    let mut mac_ids = Vec::with_capacity(defs.len());
    {
        let env = Env { toks: &toks, src: &src, syms: &syms };
        for (k, (_, edition)) in defs.iter().enumerate() {
            let (lo, hi) = groups[k];
            let mut flags = MK_RULES;
            if *edition < 2021 {
                flags |= CF_PAT_PARAM;
            }
            if *edition < 2024 {
                flags |= CF_EXPR_2021;
            }
            mac_ids.push(compile_macro(&env, &mut prog, Rules::Body { lo, hi }, flags).ok()?);
        }
    }

    let mut scr = MatchScratch::new(MatchCaps::default());
    let mut expanded = Vec::with_capacity(calls.len());
    for (j, (def_idx, _)) in calls.iter().enumerate() {
        let (lo, hi) = groups[defs.len() + j];
        let ctx_base = 1 + (j as u32) * 4;
        let exp = expand_rules(&prog, mac_ids[*def_idx], &mut toks, &src, (lo, hi), ctx_base, &mut scr).ok()?;
        expanded.push(tokens_to_string(&toks, &src, &syms, exp.lo, exp.hi));
    }
    Some(expanded)
}

#[cfg(test)]
pub(super) fn scan_crate(src: &str, cfgs: &[String], deps: &[&str]) -> Option<Vec<DeclTuple>> {
    let empty_cfgs: [String; 0] = [];
    let dep_infos: Vec<DepInfo<'_>> = deps
        .iter()
        .map(|&d| DepInfo { alias: d, name: d, root: Path::new(""), edition: 2021, cfgs: &empty_cfgs })
        .collect();
    scan_crate_with_deps(src, cfgs, 2021, &dep_infos)
}

fn scan_crate_with_deps(src: &str, cfgs: &[String], edition: u16, deps: &[DepInfo<'_>]) -> Option<Vec<DeclTuple>> {
    let mut cfgs_with_pm = cfgs.to_vec();
    if !cfgs_with_pm.iter().any(|c| c == "proc_macro") {
        cfgs_with_pm.push("proc_macro".into());
    }
    let caps = ScanCaps::from_names(|n| deps.iter().any(|d| d.alias == n || d.name == n));
    let mut local_macros: HashMap<String, (String, u16)> = HashMap::new();
    let mut dep_src_cache: HashMap<usize, Option<String>> = HashMap::new();
    let (mut out, macro_out, pm_out) =
        scan_crate_inner(src, &cfgs_with_pm, edition, caps, deps, &mut local_macros, &mut dep_src_cache, 0)?;
    out.extend(macro_out);
    out.extend(pm_out);
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn scan_crate_inner(
    src: &str,
    cfgs_with_pm: &[String],
    edition: u16,
    caps: ScanCaps,
    deps: &[DepInfo<'_>],
    local_macros: &mut HashMap<String, (String, u16)>,
    dep_src_cache: &mut HashMap<usize, Option<String>>,
    depth: u8,
) -> Option<(Vec<DeclTuple>, Vec<DeclTuple>, Vec<DeclTuple>)> {
    if depth > 4 {
        return None;
    }
    let b = src.as_bytes();
    let mut i = if src.starts_with("#!") && !src[2..].trim_start().starts_with('[') {
        src.find('\n').unwrap_or(b.len())
    } else {
        0
    };
    // `concorde-expand` collects `#[proc_macro*]` fns in ascending arena node order: round-0 root items first, then
    // `macro_rules!` expansions, then proc-macro attribute expansions (`#[proc_macro_hack]`, `#[proc_macro_error]`, `#[manyhow]`).
    let (mut out, mut macro_out, mut pm_out) = (Vec::new(), Vec::new(), Vec::new());
    let (mut pending_pm, mut cfg_enabled, mut seen_struct_helper_attr, mut seen_pm_wrapper_attr) =
        (Vec::new(), true, false, false);
    // Batched `macro_rules!` calls (local or immediate-dep `#[macro_export]`) expanded once at end of pass.
    let mut mac_defs: Vec<(String, u16)> = Vec::new();
    let mut mac_def_map: HashMap<(String, u16), usize> = HashMap::new();
    let mut mac_calls: Vec<(usize, String)> = Vec::new();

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
                cfgs_with_pm,
                caps,
                &mut pending_pm,
                &mut cfg_enabled,
                &mut seen_struct_helper_attr,
                &mut seen_pm_wrapper_attr,
                0,
            )?;
            continue;
        }
        if b[i] == b';' {
            pending_pm.clear();
            cfg_enabled = true;
            seen_struct_helper_attr = false;
            seen_pm_wrapper_attr = false;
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
                if !pending_pm.is_empty() || seen_struct_helper_attr || seen_pm_wrapper_attr {
                    return None;
                }
                let (mname, p) = read_ident(src, skip_ws_and_comments(src, peek + 1))?;
                let open = skip_ws_and_comments(src, p);
                if cfg_enabled {
                    let (mlo, mhi, _) = skip_delim(src, open)?;
                    local_macros.insert(mname.to_string(), (src[mlo..mhi].to_string(), edition));
                }
                i = skip_macro_body(src, open)?;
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
                if !pending_pm.is_empty() || seen_struct_helper_attr || seen_pm_wrapper_attr {
                    return None;
                }
                let open = skip_ws_and_comments(src, mpos + 1);
                let (mlo, mhi, _) = skip_delim(src, open)?;
                let body = &src[mlo..mhi];
                if !cfg_enabled {
                    i = skip_macro_body(src, open)?;
                    cfg_enabled = true;
                    continue;
                }
                // Fast path for `synstructure::decl_derive!`.
                if caps.synstructure && matches!(segs.as_slice(), ["decl_derive"] | ["synstructure", "decl_derive"]) {
                    let (name, helpers) = parse_decl_derive_body(body)?;
                    macro_out.push((DERIVE, name, helpers));
                    i = skip_macro_body(src, open)?;
                    cfg_enabled = true;
                    continue;
                }
                // `unsynn! { ... }` generates helper parser structs/enums only (never `#[proc_macro*]`).
                if caps.unsynn && matches!(segs.as_slice(), ["unsynn"] | ["unsynn", "unsynn"]) && !body.contains("proc_macro") {
                    i = skip_macro_body(src, open)?;
                    cfg_enabled = true;
                    continue;
                }
                // Resolve local `macro_rules!` or immediate-dep `#[macro_export] macro_rules!`.
                let resolved: Option<(String, u16)> = match segs.as_slice() {
                    [name] => local_macros.get(*name).cloned().or_else(|| {
                        let mut found: Option<(String, u16)> = None;
                        for (di, d) in deps.iter().enumerate() {
                            if d.root.as_os_str().is_empty() {
                                continue;
                            }
                            let dsrc = dep_src_cache
                                .entry(di)
                                .or_insert_with(|| std::fs::read_to_string(d.root).ok());
                            if let Some(s) = dsrc.as_deref()
                                && let Some(mb) = find_exported_macro_rules(s, d.cfgs, name)
                            {
                                if found.is_some() {
                                    return None;
                                }
                                found = Some((mb, d.edition));
                            }
                        }
                        found
                    }),
                    [dep_seg, name] => {
                        let mut found: Option<(String, u16)> = None;
                        for (di, d) in deps.iter().enumerate() {
                            if (d.alias == *dep_seg || d.name == *dep_seg) && !d.root.as_os_str().is_empty() {
                                let dsrc = dep_src_cache
                                    .entry(di)
                                    .or_insert_with(|| std::fs::read_to_string(d.root).ok());
                                if let Some(s) = dsrc.as_deref()
                                    && let Some(mb) = find_exported_macro_rules(s, d.cfgs, name)
                                {
                                    found = Some((mb, d.edition));
                                    break;
                                }
                            }
                        }
                        found
                    }
                    _ => None,
                };
                let (def_body, def_ed) = resolved?;
                let key = (def_body, def_ed);
                let def_idx = match mac_def_map.get(&key) {
                    Some(&idx) => idx,
                    None => {
                        let idx = mac_defs.len();
                        mac_defs.push(key.clone());
                        mac_def_map.insert(key, idx);
                        idx
                    }
                };
                mac_calls.push((def_idx, body.to_string()));
                i = skip_macro_body(src, open)?;
                cfg_enabled = true;
                continue;
            }
        }
        if seen_struct_helper_attr {
            if !matches!(kw, "struct" | "enum") {
                return None;
            }
            seen_struct_helper_attr = false;
        }
        if kw == "fn" {
            let (fn_name, fn_after) = read_ident(src, skip_ws_and_comments(src, pos))?;
            if cfg_enabled && seen_pm_wrapper_attr && pending_pm.is_empty() {
                // `#[manyhow]` or `#[proc_macro_error]` without a co-located `#[proc_macro*]`: bail conservatively.
                return None;
            }
            if !pending_pm.is_empty() {
                if cfg_enabled {
                    if !is_pub_plain {
                        return None;
                    }
                    for attr in pending_pm.drain(..) {
                        let dst = if seen_pm_wrapper_attr { &mut pm_out } else { &mut out };
                        match attr {
                            PmAttr::Bang => dst.push((BANG, fn_name.to_string(), vec![])),
                            PmAttr::Attr => dst.push((ATTR, fn_name.to_string(), vec![])),
                            PmAttr::Derive(name, helpers) => dst.push((DERIVE, name, helpers)),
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
            seen_pm_wrapper_attr = false;
            peek = fn_after;
        } else if cfg_enabled && (!pending_pm.is_empty() || seen_pm_wrapper_attr) {
            return None;
        } else {
            pending_pm.clear();
            seen_pm_wrapper_attr = false;
        }
        cfg_enabled = true;
        i = skip_item_tail(src, kw, peek)?;
    }

    if !mac_calls.is_empty() {
        let expanded = expand_macro_calls(&mac_defs, &mac_calls)?;
        for exp_src in expanded {
            let (sub_direct, sub_macro, sub_pm) = scan_crate_inner(
                &exp_src,
                cfgs_with_pm,
                edition,
                caps,
                deps,
                local_macros,
                dep_src_cache,
                depth + 1,
            )?;
            macro_out.extend(sub_direct);
            macro_out.extend(sub_macro);
            pm_out.extend(sub_pm);
        }
    }

    Some((out, macro_out, pm_out))
}
