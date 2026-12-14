//! Type errors fail the build (docs/TYPES.md, rules 240-259). A user-crate body the checker could not type the way
//! rustc does (a type error rustc reports, or a gap of the checker: unsupported, a mismatch, a bound that does not
//! hold, an undecided type) is not lowered into something that runs wrongly: the build stops with an `error:` per
//! problem at its `file:line:col`. The std graph is valid by construction: a failed std body stays a stub that traps
//! if called, counted on the scoreboard (and warned about when main reaches it, `pipeline::build`).

use concorde_check::ast::{Body, NONE};
use concorde_check::errors::ek;
use concorde_check::exec::Verdict;
use concorde_check::facts::Facts;
use concorde_check::typed::TypedBody;
use concorde_expand::driver::Expander;
use std::path::Path;

/// Where errors are shown: a token's place is the first token of the outermost macro call whose expansion made it
/// (tokens a macro copied from its arguments keep their own place), as `file:line:col` with the file as the user named
/// it.
pub struct Places<'a> {
    pub ex: &'a Expander,
    /// The arena node of each node of the merged tree (`World::merged_old`).
    pub merged_old: &'a [u32],
    pub user_file: &'a str,
}

impl Places<'_> {
    fn tok(&self, tok: u32) -> Option<String> {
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
        Some(format!("{}:{line}:{col}", shown(&path, self.user_file)))
    }

    /// The place of merged-tree node `node` (a def's `World::defs[..].node`): its first token.
    fn arena(&self, node: u32) -> Option<String> {
        let old = *self.merged_old.get(node as usize)?;
        let tok = *self.ex.arena.tok_lo.get(old as usize)?;
        self.tok(tok)
    }

    /// The place of node `n` of `b` (the nearest node up the tree that has a token; `NONE`: the body's first such
    /// node).
    fn node(&self, b: &Body, n: u32) -> Option<String> {
        let mut x = n;
        for _ in 0..4096 {
            if x == NONE || x as usize >= b.len() {
                break;
            }
            if b.tok[x as usize] != NONE {
                return self.tok(b.tok[x as usize]);
            }
            x = b.parent[x as usize];
        }
        let t = b.tok.iter().copied().find(|&t| t != NONE)?;
        self.tok(t)
    }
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
fn of_body(places: &Places, tb: &TypedBody, v: &Verdict) -> Vec<Found> {
    let mut out: Vec<Found> = tb
        .errors
        .iter()
        .map(|e| Found {
            def: tb.def,
            kind: e.kind,
            msg: e.msg.clone(),
            at: places.node(&tb.body, e.node),
            ..of_node(tb, e.node)
        })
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
        out.push(Found { def: tb.def, kind, msg, at: places.node(&tb.body, NONE), ..of_node(tb, NONE) });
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
        let at = e.at.as_deref().unwrap_or("-");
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
        out.push((k, Found { def: d, kind, msg, at: places.arena(node), node: NONE, node_kind: "-" }));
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
