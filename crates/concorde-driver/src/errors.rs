//! Type errors fail the build (docs/TYPES.md, rules 240-259). A user-crate body the checker could not type the way
//! rustc does (a type error rustc reports, or a gap of the checker: unsupported, a mismatch, a bound that does not
//! hold, an undecided type) is not lowered into something that runs wrongly: the build stops with an `error:` per
//! problem at its `file:line:col` with a cold-path caret source snippet (and rich JSON spans under
//! `--error-format=json`). Zero extra work runs on succeeding builds.

use concorde_check::ast::{Body, NONE};
use concorde_check::errors::ek;
use concorde_check::exec::Verdict;
use concorde_check::facts::Facts;
use concorde_check::typed::TypedBody;
use concorde_expand::driver::Expander;
use std::path::Path;

/// Cold-path source location + single-line snippet for human caret output and `--error-format=json` `spans`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanLoc {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub len: u32,
    pub byte_start: u32,
    pub byte_end: u32,
    pub source_line: Option<String>,
}

impl SpanLoc {
    pub fn display_at(&self) -> String {
        format!("{}:{}:{}", self.file, self.line, self.col)
    }

    pub fn col_end(&self) -> u32 {
        let max_end = self.source_line.as_deref().map_or(u32::MAX, |s| s.chars().count() as u32 + 1);
        self.col.saturating_add(self.len.max(1)).min(max_end).max(self.col.saturating_add(1))
    }
}

/// Prefix marking an `Err(String)` whose individual diagnostics were already emitted to stderr, so `main::run` exits
/// with status 1 without printing a redundant summary `error:` line (preventing inflated Cargo error counts).
pub const ALREADY_REPORTED_PREFIX: &str = "\x00";

/// Where errors are shown: a token's place is the first token of the outermost macro call whose expansion made it
/// (tokens a macro copied from its arguments keep their own place), as `file:line:col` with the file as the user named
/// it (after `--remap-path-prefix`).
pub struct Places<'a> {
    pub ex: &'a Expander,
    /// The arena node of each node of the merged tree (`World::merged_old`).
    pub merged_old: &'a [u32],
    pub user_file: &'a str,
    pub remap: &'a [(String, String)],
}

/// Extracts the 1-based `line_no`-th line from raw UTF-8/lossy bytes (stripping trailing `\r`).
fn slice_line(bytes: &[u8], line_no: u32) -> Option<String> {
    if line_no == 0 {
        return None;
    }
    let mut cur = 1u32;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if cur == line_no {
            let end = bytes[i..].iter().position(|&c| c == b'\n').map_or(bytes.len(), |k| i + k);
            let line = &bytes[start..end];
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            return Some(String::from_utf8_lossy(line).into_owned());
        }
        if b == b'\n' {
            cur += 1;
            start = i + 1;
        }
    }
    if cur == line_no && start <= bytes.len() {
        let line = bytes[start..].strip_suffix(b"\r").unwrap_or(&bytes[start..]);
        return Some(String::from_utf8_lossy(line).into_owned());
    }
    None
}

impl Places<'_> {
    fn tok_span(&self, tok: u32) -> Option<SpanLoc> {
        let ex = self.ex;
        let mut tok = tok;
        let mut c = ex.toks.ctx.get(tok as usize).copied().unwrap_or(0);
        for _ in 0..256 {
            if c == 0 {
                break;
            }
            let Some(x) = ex.hyg.ctx.get(c as usize).and_then(|d| ex.hyg.expn.get(d.expn as usize)) else { break };
            tok = x.call_tok;
            c = x.call_ctx;
        }
        let (path, line, col) = ex.locate(tok as usize)?;
        let raw_lo = ex.toks.lo.get(tok as usize).copied().unwrap_or(0);
        let raw_hi = ex.toks.hi.get(tok as usize).copied().unwrap_or(raw_lo);
        let tok_len = raw_hi.saturating_sub(raw_lo).max(1);
        let (byte_start, byte_end, source_line) = if let Some(fi) = ex.file_of_tok(tok as usize) {
            let fstart = ex.files[fi].start as usize;
            let fend = ex.files.get(fi + 1).map_or(ex.src.base.len(), |f| f.start as usize).min(ex.src.base.len());
            let bstart = (ex.site_of(raw_lo) as usize).saturating_sub(fstart) as u32;
            let sl = (fstart <= fend).then(|| slice_line(&ex.src.base[fstart..fend], line)).flatten();
            (bstart, bstart.saturating_add(tok_len), sl)
        } else {
            (0, tok_len, None)
        };
        let source_line = source_line.or_else(|| std::fs::read(&path).ok().and_then(|b| slice_line(&b, line)));
        let file = apply_remap(&shown(&path, self.user_file), self.remap);
        Some(SpanLoc {
            file,
            line,
            col,
            len: tok_len,
            byte_start,
            byte_end,
            source_line,
        })
    }

    /// The place of merged-tree node `node` (a def's `World::defs[..].node`): its first token.
    fn arena_span(&self, node: u32) -> Option<SpanLoc> {
        let old = *self.merged_old.get(node as usize)?;
        let tok = *self.ex.arena.tok_lo.get(old as usize)?;
        self.tok_span(tok)
    }

    /// The rich span of node `n` of `b` (nearest ancestor with a token; `NONE`: first token in the body).
    pub(crate) fn node_span(&self, b: &Body, n: u32) -> Option<SpanLoc> {
        let mut x = n;
        for _ in 0..4096 {
            if x == NONE || x as usize >= b.len() {
                break;
            }
            if b.tok[x as usize] != NONE {
                return self.tok_span(b.tok[x as usize]);
            }
            x = b.parent[x as usize];
        }
        let t = b.tok.iter().copied().find(|&t| t != NONE)?;
        self.tok_span(t)
    }
}

/// Renders one `rustc`-style human diagnostic with optional caret source snippet.
pub fn format_diagnostic(code: Option<&str>, msg: &str, span: Option<&SpanLoc>, item: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    match code {
        Some(c) => {
            let _ = writeln!(out, "error[{c}]: {msg}");
        }
        None => {
            let _ = writeln!(out, "error: {msg}");
        }
    }
    match span {
        Some(sp) => {
            let num = sp.line.to_string();
            let w = num.len().max(1);
            let pad = " ".repeat(w);
            if let Some(src) = &sp.source_line {
                let _ = writeln!(out, "{pad}--> {}:{}:{}", sp.file, sp.line, sp.col);
                let _ = writeln!(out, "{pad} |");
                let _ = writeln!(out, "{num} | {src}");
                let caret_pad = " ".repeat(sp.col.saturating_sub(1) as usize);
                let carets = "^".repeat(sp.col_end().saturating_sub(sp.col).max(1) as usize);
                let _ = writeln!(out, "{pad} | {caret_pad}{carets}");
            } else if !item.is_empty() {
                let _ = writeln!(out, "  --> {}:{}:{} (in `{item}`)", sp.file, sp.line, sp.col);
            } else {
                let _ = writeln!(out, "  --> {}:{}:{}", sp.file, sp.line, sp.col);
            }
        }
        None if !item.is_empty() => {
            let _ = writeln!(out, "  --> in `{item}`");
        }
        None => {}
    }
    out
}

/// Serializes one diagnostic as a rustc-compatible JSON object with populated `spans` when `span` is present.
pub fn format_json_diagnostic(code: Option<&str>, msg: &str, span: Option<&SpanLoc>, rendered: &str) -> String {
    use crate::rustc::json_str;
    let code_json = code.map_or_else(
        || "null".to_string(),
        |c| format!("{{\"code\":{},\"explanation\":null}}", json_str(c)),
    );
    let spans_json = match span {
        Some(sp) => {
            let col_end = sp.col_end();
            let text_json = match &sp.source_line {
                Some(line) => format!(
                    "[{{\"text\":{},\"highlight_start\":{},\"highlight_end\":{}}}]",
                    json_str(line),
                    sp.col,
                    col_end
                ),
                None => "[]".to_string(),
            };
            format!(
                "[{{\"file_name\":{},\"byte_start\":{},\"byte_end\":{},\"line_start\":{},\"line_end\":{},\
                 \"column_start\":{},\"column_end\":{},\"is_primary\":true,\"text\":{text_json},\
                 \"label\":null,\"suggested_replacement\":null,\"suggestion_applicability\":null,\"expansion\":null}}]",
                json_str(&sp.file),
                sp.byte_start,
                sp.byte_end,
                sp.line,
                sp.line,
                sp.col,
                col_end
            )
        }
        None => "[]".to_string(),
    };
    format!(
        "{{\"$message_type\":\"diagnostic\",\"message\":{},\"code\":{code_json},\"level\":\"error\",\
         \"spans\":{spans_json},\"children\":[],\"rendered\":{}}}",
        json_str(msg),
        json_str(&format!("{rendered}\n"))
    )
}

/// Emits one diagnostic to stderr in either human caret format or `--error-format=json` format.
pub fn emit_diagnostic(json: bool, code: Option<&str>, msg: &str, span: Option<&SpanLoc>, item: &str) {
    let rendered = format_diagnostic(code, msg, span, item);
    if json {
        eprintln!("{}", format_json_diagnostic(code, msg, span, &rendered));
    } else {
        eprint!("{rendered}");
    }
}

/// Applies `--remap-path-prefix FROM=TO` (last matching prefix wins) to a diagnostic file path.
pub fn apply_remap(path: &str, remap: &[(String, String)]) -> String {
    if let Some((from, to)) = remap.iter().rev().find(|(f, _)| !f.is_empty() && path.starts_with(f.as_str())) {
        return format!("{to}{}", &path[from.len()..]);
    }
    path.to_string()
}

/// `path` as rustc names it: the root file as given on the command line, the crate's other files relative to its
/// directory the same way.
fn shown(path: &Path, user_file: &str) -> String {
    let given = Path::new(user_file);
    if let Ok(root) = std::fs::canonicalize(given) {
        if root == path {
            return user_file.to_string();
        }
        if let (Some(dir), Some(gdir)) = (root.parent(), given.parent())
            && let Ok(rel) = path.strip_prefix(dir)
        {
            return gdir.join(rel).to_string_lossy().to_string();
        }
    }
    path.to_string_lossy().to_string()
}

/// One error of a body: the message and where.
#[derive(Clone)]
pub struct Found {
    pub def: u32,
    pub kind: u8,
    pub msg: String,
    pub at: Option<SpanLoc>,
    /// The node (local to the body; `NONE`: none) and its kind, for the dev list.
    pub node: u32,
    pub node_kind: &'static str,
}

fn make_found(tb: &TypedBody, places: &Places, kind: u8, msg: String, node: u32) -> Found {
    let node_kind = tb.body.kind.get(node as usize).map_or("-", |&k| concorde_syntax::ast::kind_name(k));
    Found { def: tb.def, kind, msg, at: places.node_span(&tb.body, node), node, node_kind }
}

/// The errors of a typed body that is not clean (its verdict's when the body carries none).
fn of_body(places: &Places, tb: &TypedBody, v: &Verdict) -> Vec<Found> {
    let mut out: Vec<Found> =
        tb.errors.iter().map(|e| make_found(tb, places, e.kind, e.msg.clone(), e.node)).collect();
    if out.is_empty() && *v != Verdict::Clean {
        let (kind, msg) = match v {
            Verdict::Unsupported(u) => (ek::UNSUPPORTED, format!("unsupported: {u}")),
            Verdict::TypeError(m) => (ek::MISMATCH, m.clone()),
            Verdict::ErrorType(k) => (ek::ERROR_TYPE, format!("this {k} has an error type")),
            Verdict::InferLeft(k) => (ek::INFER_LEFT, format!("type annotations needed: this {k} has an undecided type")),
            Verdict::Clean => unreachable!(),
        };
        out.push(make_found(tb, places, kind, msg, NONE));
    }
    out
}

/// The errors that fail the build (docs/TYPES.md, rules 240-259): those of the crates `own` (the user crate first, then
/// the libraries compiled from source with it, whose own `concorde rustc` compiles nothing) in the bodies that failed
/// before the check (`fails`), the typed bodies (`typed`, with their verdicts) and the item headers. A lenient error
/// fails nothing. `CONCORDE_TYPE_ERRORS=<file>` lists every crate's errors there (`list`; `crate_names` by crate).
#[allow(clippy::too_many_arguments)]
pub fn of_build(
    places: &Places,
    f: &Facts,
    sw: &concorde_ty::solve_cpu::World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    fails: &[(u32, &str)],
    ordered: &[std::sync::Arc<TypedBody>],
    verdicts: &[Verdict],
    own: &[u32],
    crate_names: impl FnOnce() -> Vec<String>,
) -> Vec<Found> {
    let all = std::env::var_os("CONCORDE_TYPE_ERRORS").is_some();
    let max_own = own.iter().copied().max().unwrap_or(0);
    let own_mask: u64 = if !own.is_empty() && max_own < 64 {
        own.iter().fold(0u64, |m, &k| m | (1u64 << k))
    } else {
        0
    };
    let own_set: Option<concorde_cpu::FxSet<u32>> =
        (max_own >= 64 && own.len() > 4).then(|| own.iter().copied().collect());
    let is_own = |k: u32| -> bool {
        if own_mask != 0 {
            k < 64 && (own_mask & (1u64 << k)) != 0
        } else if let Some(s) = &own_set {
            s.contains(&k)
        } else {
            own.contains(&k)
        }
    };
    let krate = |d: u32| f.krate.get(d as usize).copied().unwrap_or(u32::MAX);
    let (mut failing, mut listed) = (vec![], vec![]);
    let mut found = |k: u32, e: Found| {
        if is_own(k) && e.kind & ek::LENIENT == 0 {
            failing.push(e.clone());
        }
        if all {
            listed.push((k, e));
        }
    };
    for &(d, why) in fails {
        let msg = format!("body not prepared: {why}");
        found(krate(d), Found { def: d, kind: 0, msg, at: None, node: NONE, node_kind: "-" });
    }
    // Check `Verdict::Clean` FIRST before dereferencing `Arc<TypedBody>` or reading `f.krate` so clean std/dep bodies
    // (~99.9% of bodies) never cache-miss serially between type check and lowering.
    for (tb_arc, v) in ordered.iter().zip(verdicts) {
        if !all && *v == Verdict::Clean {
            continue;
        }
        let tb = &**tb_arc;
        let k = krate(tb.def);
        if (*v != Verdict::Clean || (all && !tb.errors.is_empty())) && (all || is_own(k)) {
            of_body(places, tb, v).into_iter().for_each(|e| found(k, e));
        }
    }
    if !own.is_empty() {
        for (k, e) in of_headers(sw, tcx, f, &is_own, places) {
            found(k, e);
        }
    }
    if all {
        list(&listed, f, &crate_names());
    }
    failing
}

/// Prints the user crate's errors (with cold-path caret snippets or JSON spans) and returns the summary build error
/// (prefixed with [`ALREADY_REPORTED_PREFIX`] so `main::run` does not emit a duplicate summary `error:` diagnostic).
pub fn report(found: &[Found], f: &Facts, json: bool) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut n = 0;
    for e in found {
        let key = (e.msg.clone(), e.at.as_ref().map(SpanLoc::display_at));
        if !seen.insert(key) {
            continue;
        }
        n += 1;
        let item = f.paths.get(e.def as usize).map_or("", |s| s.as_str());
        emit_diagnostic(json, ek::code(e.kind), &e.msg, e.at.as_ref(), item);
    }
    let s = if n == 1 { "" } else { "s" };
    format!("{ALREADY_REPORTED_PREFIX}could not compile: {n} type error{s}")
}

/// `CONCORDE_TYPE_ERRORS=<file>` (a dev aid): every error of every crate, one line each,
/// `crate<TAB>kind<TAB>item<TAB>place<TAB>message<TAB>#node kind`; the kind of an error of a group that is off by
/// default reads `lenient <kind>` (it fails no build).
fn list(found: &[(u32, Found)], f: &Facts, crate_names: &[String]) {
    let Some(path) = std::env::var_os("CONCORDE_TYPE_ERRORS") else { return };
    use std::io::Write;
    let Ok(mut out) = std::fs::File::create(path) else { return };
    for (k, e) in found {
        let item = f.paths.get(e.def as usize).map_or("", |s| s.as_str());
        let cr = crate_names.get(*k as usize).map_or("?", |s| s.as_str());
        let name = ek::NAMES.get((e.kind & !ek::LENIENT) as usize).copied().unwrap_or("?");
        let kind = if e.kind & ek::LENIENT != 0 { format!("lenient {name}") } else { name.to_string() };
        let at = e.at.as_ref().map_or_else(|| "-".to_string(), SpanLoc::display_at);
        let _ = writeln!(out, "{cr}\t{kind}\t{item}\t{at}\t{}\t#{} {}", e.msg, e.node as i32, e.node_kind);
    }
}

/// The user crate's item headers that do not lower: a type that names nothing (`struct S { x: NoSuch }`, `fn f() ->
/// NoSuch`), a bound on a trait that resolves to nothing, an impl of one. rustc rejects them whether or not a body
/// uses the item; the checker only sees what bodies use.
fn of_headers(
    sw: &concorde_ty::solve_cpu::World,
    tcx: &concorde_ty::solve_cpu::Tcx,
    f: &Facts,
    is_own: &impl Fn(u32) -> bool,
    places: &Places,
) -> Vec<(u32, Found)> {
    use concorde_ty::consts::tf;
    let mut out = vec![];
    // 0: fine, 1: a construct the header lowering left unsupported (lenient: `{unsupported:impl-trait}`, a default
    // with const parameters), 2: names nothing (an error type with no reason).
    let bad = |t: u32| -> u8 {
        if t == 0 || t == u32::MAX || t & concorde_ty::consts::CONST_TAG != 0 {
            return 0;
        }
        let fl = tcx.flags(t);
        if fl & tf::HAS_ERROR == 0 && fl & tf::HAS_UNSUPPORTED == 0 {
            return 0;
        }
        // (An error leaf with a reason is unsupported; the CPU's types carry `HAS_ERROR` only.)
        let (mut stack, mut kids) = (vec![t], vec![]);
        for _ in 0..4096 {
            let Some(x) = stack.pop() else { break };
            if x == 0 || x == u32::MAX || x & concorde_ty::consts::CONST_TAG != 0 || tcx.flags(x) & tf::HAS_ERROR == 0 {
                continue;
            }
            let e = tcx.ent(x);
            if e[0] == concorde_ty::consts::tk::ERROR && e[1] == 0 {
                return 2;
            }
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
        1
    };
    let mut push = |k: u32, d: u32, how: u8, msg: String| {
        let node = sw.defs.get(d as usize).map_or(NONE, |x| x.node);
        let kind = if how == 1 { ek::ERROR_TYPE | ek::LENIENT } else { ek::ERROR_TYPE };
        out.push((k, Found { def: d, kind, msg, at: places.arena_span(node), node: NONE, node_kind: "-" }));
    };
    for d in 0..sw.defs.len() as u32 {
        let Some(&k) = f.krate.get(d as usize) else { continue };
        if !is_own(k) {
            continue;
        }
        let t = sw.ty_of.get(d as usize).copied().unwrap_or(0);
        let how = bad(t);
        if how != 0 {
            push(k, d, how, "cannot find a type in this item's signature (an error type)".into());
        }
        for pr in sw.preds_of(d) {
            let args_bad = if pr.kind == concorde_ty::consts::pk::TRAIT && pr.a != 0 {
                tcx.list(pr.a).iter().map(|&x| bad(x)).max().unwrap_or(0)
            } else {
                0
            };
            let how = if pr.kind == concorde_ty::consts::pk::TRAIT && pr.b == NONE { 2 } else { args_bad };
            if how != 0 {
                push(k, d, how, "cannot find a type or trait in this item's bounds".into());
                break;
            }
        }
    }
    for im in &sw.impls {
        let Some(&k) = f.krate.get(im.def as usize) else { continue };
        if !is_own(k) {
            continue;
        }
        let no_trait = im.flags & concorde_ty::index::iflag::TRAIT != 0 && im.trait_def == NONE;
        let how = match bad(im.self_ty) {
            _ if no_trait => 2,
            0 if im.flags & concorde_ty::index::iflag::ERROR != 0 => 2,
            h => h,
        };
        if how != 0 {
            push(k, im.def, how, "cannot find a type or trait in this impl's header".into());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_human_caret_snippet_and_rich_json_span() {
        let sp = SpanLoc {
            file: "src/main.rs".into(),
            line: 12,
            col: 18,
            len: 4,
            byte_start: 120,
            byte_end: 124,
            source_line: Some("    let x: i32 = \"hi\";".into()),
        };
        let rendered = format_diagnostic(Some("E0308"), "mismatched types", Some(&sp), "main");
        assert!(rendered.contains("error[E0308]: mismatched types\n"), "{rendered}");
        assert!(rendered.contains("  --> src/main.rs:12:18\n"), "{rendered}");
        assert!(rendered.contains("12 |     let x: i32 = \"hi\";\n"), "{rendered}");
        assert!(rendered.contains("   |                  ^^^^\n"), "{rendered}");

        let json = format_json_diagnostic(Some("E0308"), "mismatched types", Some(&sp), &rendered);
        assert!(json.contains("\"file_name\":\"src/main.rs\""), "{json}");
        assert!(json.contains("\"line_start\":12,\"line_end\":12,\"column_start\":18,\"column_end\":22"), "{json}");
        assert!(json.contains("\"is_primary\":true"), "{json}");
        assert!(json.contains("\"highlight_start\":18,\"highlight_end\":22"), "{json}");
    }

    #[test]
    fn slices_lines_with_crlf_and_eof_without_newline() {
        let src = b"first\r\nsecond\nthird";
        assert_eq!(slice_line(src, 1).as_deref(), Some("first"));
        assert_eq!(slice_line(src, 2).as_deref(), Some("second"));
        assert_eq!(slice_line(src, 3).as_deref(), Some("third"));
        assert_eq!(slice_line(src, 4), None);
    }

    #[test]
    fn remaps_diagnostic_file_paths() {
        let remap = vec![("/tmp/work".into(), "/src".into()), ("/tmp/work/sub".into(), "/sub".into())];
        assert_eq!(apply_remap("/tmp/work/main.rs", &remap), "/src/main.rs");
        assert_eq!(apply_remap("/tmp/work/sub/lib.rs", &remap), "/sub/lib.rs");
        assert_eq!(apply_remap("/other/a.rs", &remap), "/other/a.rs");
    }
}
