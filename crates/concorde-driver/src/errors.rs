//! Type errors fail the build (docs/TYPES.md, rules 240-259). A user-crate body the checker could not type the way
//! rustc does (a type error rustc reports, or a gap of the checker: unsupported, a mismatch, a bound that does not
//! hold, an undecided type) is not lowered into something that runs wrongly: the build stops with an `error:` per
//! problem at its `file:line:col`. The std graph is valid by construction: a failed std body stays a stub that traps
//! if called, counted on the scoreboard (and warned about when main reaches it, `pipeline::build`).

use concorde_check::ast::{Body, NONE};
use concorde_check::errors::{TypeErr, ek};
use concorde_check::exec::Verdict;
use concorde_check::facts::Facts;
use concorde_check::typed::TypedBody;
use concorde_expand::driver::Expander;
use std::path::Path;

/// The source location of `tok`: the first token of the outermost macro call whose expansion made it (tokens a macro
/// copied from its arguments keep their own place), as `file:line:col` with the file as the user named it.
fn place(ex: &Expander, tok: u32, user_file: &str) -> Option<String> {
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
    Some(format!("{}:{line}:{col}", shown(&path, user_file)))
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

/// The location of node `n` of `b` (the nearest node up the tree that has a token; `NONE`: the body's first such node).
fn node_place(ex: &Expander, b: &Body, n: u32, user_file: &str) -> Option<String> {
    let mut x = n;
    for _ in 0..4096 {
        if x == NONE || x as usize >= b.len() {
            break;
        }
        if b.tok[x as usize] != NONE {
            return place(ex, b.tok[x as usize], user_file);
        }
        x = b.parent[x as usize];
    }
    let t = b.tok.iter().copied().find(|&t| t != NONE)?;
    place(ex, t, user_file)
}

/// One error of a body: the message and where.
#[derive(Clone)]
pub struct Found {
    pub def: u32,
    pub kind: u8,
    pub msg: String,
    pub at: Option<String>,
    /// The node (local to the body; `NONE`: none) and its kind, for the dev list.
    pub node: u32,
    pub node_kind: &'static str,
}

/// A `Found` with only node `n` of `tb` filled in.
fn of_node(tb: &TypedBody, n: u32) -> Found {
    let node_kind = tb.body.kind.get(n as usize).map_or("-", |&k| concorde_syntax::ast::kind_name(k));
    Found { def: tb.def, kind: 0, msg: String::new(), at: None, node: n, node_kind }
}

/// The errors of a typed body that is not clean (its verdict's when the body carries none).
pub fn of_body(ex: &Expander, tb: &TypedBody, v: &Verdict, user_file: &str) -> Vec<Found> {
    let at = |e: &TypeErr| node_place(ex, &tb.body, e.node, user_file);
    let mut out: Vec<Found> = tb
        .errors
        .iter()
        .map(|e| Found { def: tb.def, kind: e.kind, msg: e.msg.clone(), at: at(e), ..of_node(tb, e.node) })
        .collect();
    if out.is_empty() && *v != Verdict::Clean {
        let (kind, msg) = match v {
            Verdict::Unsupported(u) => (ek::UNSUPPORTED, format!("unsupported: {u}")),
            Verdict::TypeError(m) => (ek::MISMATCH, m.clone()),
            Verdict::ErrorType(k) => (ek::ERROR_TYPE, format!("this {k} has an error type")),
            Verdict::InferLeft(k) => {
                (ek::INFER_LEFT, format!("type annotations needed: this {k} has an undecided type"))
            }
            Verdict::Clean => unreachable!(),
        };
        out.push(Found { def: tb.def, kind, msg, at: node_place(ex, &tb.body, NONE, user_file), ..of_node(tb, NONE) });
    }
    out
}

/// Prints the user crate's errors (rustc's layout: the message, then where and in which item) and the build's error.
pub fn report(found: &[Found], f: &Facts) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut n = 0;
    for e in found {
        if !seen.insert((e.msg.clone(), e.at.clone())) {
            continue;
        }
        n += 1;
        let item = f.paths.get(e.def as usize).map_or("", |s| s.as_str());
        eprintln!("error: {}", e.msg);
        match &e.at {
            Some(at) => eprintln!("  --> {at} (in `{item}`)"),
            None => eprintln!("  --> in `{item}`"),
        }
    }
    let s = if n == 1 { "" } else { "s" };
    format!("could not compile: {n} type error{s} in the user crate (the checker could not type it as rustc does)")
}

/// `CONCORDE_TYPE_ERRORS=<file>` (a dev aid): every error of every crate, one line each,
/// `crate<TAB>kind<TAB>item<TAB>place<TAB>message<TAB>#node kind`.
pub fn list(found: &[(u32, Found)], f: &Facts, crate_names: &[String]) {
    let Some(path) = std::env::var_os("CONCORDE_TYPE_ERRORS") else { return };
    use std::io::Write;
    let Ok(mut out) = std::fs::File::create(path) else { return };
    for (k, e) in found {
        let item = f.paths.get(e.def as usize).map_or("", |s| s.as_str());
        let cr = crate_names.get(*k as usize).map_or("?", |s| s.as_str());
        let kind = ek::NAMES.get(e.kind as usize).copied().unwrap_or("?");
        let at = e.at.as_deref().unwrap_or("-");
        let _ = writeln!(out, "{cr}\t{kind}\t{item}\t{at}\t{}\t#{} {}", e.msg, e.node as i32, e.node_kind);
    }
}
