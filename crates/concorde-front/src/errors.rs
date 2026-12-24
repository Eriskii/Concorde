//! The front's errors: parse errors of loaded files and of bodies and macro outputs, and `mod name;` files not found.

use concorde_expand::driver::Expander;
use concorde_load::Loaded;

/// A `mod name;` whose file is not there (`Loaded::missing_mods`) fails the build if its declaration is still there after
/// expansion: rustc loads the file when expansion reaches the declaration, which an attribute macro consuming the module
/// around it (`#[attr] mod m { mod gone; }`) never lets happen.
/// With `limit`, only the crates before that expander id (the host's world of a shared build).
pub(crate) fn missing_modules(ld: &Loaded, ex: &Expander, limit: Option<u16>) -> Result<(), String> {
    let live = |node: u32| {
        let (mut n, mut steps) = (node, 0);
        // Up the parents (a forest: bounded by the arena's size).
        while n != concorde_expand::arena::NONE && (n as usize) < ex.arena.len() && steps <= ex.arena.len() {
            if ex.dead[n as usize] != 0 {
                return false;
            }
            n = ex.arena.parent[n as usize];
            steps += 1;
        }
        true
    };
    let kept: Vec<&str> = ld
        .missing_mods
        .iter()
        .filter(|(m, _)| ld.modules.get(*m as usize).is_none_or(|r| r.decl_node == u32::MAX || live(r.decl_node)))
        .filter(|(m, _)| {
            let Some(lim) = limit else { return true };
            let node = ld.modules.get(*m as usize).map_or(u32::MAX, |r| r.decl_node);
            node == u32::MAX || (node as usize) >= ex.arena.len() || ex.crate_of(node) < lim
        })
        .map(|(_, msg)| msg.as_str())
        .collect();
    match kept.is_empty() {
        true => Ok(()),
        false => Err(format!("{} file(s) not found: {}", kept.len(), kept.join("; "))),
    }
}

/// The macros, attributes and derives that nothing was found for, and the expansions that failed, in the crates that
/// are not std's: each on a line of its own, with its place. `limit` as in `missing_modules`.
pub(crate) fn unknown_names(ex: &Expander, bodies: bool, limit: Option<u16>) -> Result<(), String> {
    /// (So many attributes of a macro whose crate is missing would hide the message that says so.)
    const MOST: usize = 50;
    let all = ex.unknown_names(bodies, limit).into_iter();
    let mut all: Vec<_> = all.map(|(t, m)| (ex.locate(t as usize), m)).collect();
    all.sort();
    all.dedup();
    let n = all.len();
    let lines = all.into_iter().take(MOST).map(|(at, msg)| match at {
        Some((path, line, col)) => format!("{msg}\n --> {}:{line}:{col}", path.display()),
        None => msg,
    });
    let mut text = lines.collect::<Vec<_>>().join("\nerror: ");
    if n > MOST {
        text += &format!("\n(and {} more)", n - MOST);
    }
    if n == 0 { Ok(()) } else { Err(text) }
}

/// A parse error in a loaded file (`Loaded::diags`, none on the std graph) fails the build, as rustc's does: the file's
/// arena would be spliced without what the error cut off.
pub(crate) fn load_syntax_errors(ld: &Loaded) -> Result<(), String> {
    // A file brought in by `include!` is parsed by the loader as items, but the expander reads it again and parses it
    // as what its position takes (`include!("f.rs")` in a body may be an expression or statements: tests/ui
    // `macro-comma-support-rpass.rs`), reporting its own errors: the loader's are not the file's.
    let included = |d: &&concorde_load::output::Diag| {
        ld.files.get(d.file as usize).is_some_and(|r| r.kind == concorde_load::output::FileKind::Include)
    };
    let errs: Vec<_> = ld.diags.iter().filter(|d| !included(d)).collect();
    let Some(d) = errs.first() else { return Ok(()) };
    let at = |d: &concorde_load::output::Diag| {
        let f = d.file as usize;
        let path = ld.files.get(f).map_or_else(|| "<unknown file>".into(), |r| r.path.display().to_string());
        match (ld.lo().get(d.token as usize), ld.file_start.get(f)) {
            (Some(&lo), Some(&start)) if start <= lo => {
                let text = &ld.src()[start as usize..lo as usize];
                let line = 1 + text.iter().filter(|&&b| b == b'\n').count();
                let col = 1 + text.iter().rev().take_while(|&&b| b != b'\n').count();
                format!("{path}:{line}:{col}")
            }
            _ => path,
        }
    };
    if concorde_cpu::trace::front("errors") {
        for d in &errs {
            eprintln!("syntax error: {} at {}", d.message, at(d));
        }
    }
    Err(more(format!("parse error: {} at {}", d.message, at(d)), errs.len()))
}

/// A unit that fails to parse (an expansion's output or a body) leaves nodes whose subtree sizes are not consistent:
/// splicing them would copy nodes twice or drop them (`binding/pat-ranges.rs` wrote 4.29M rows into columns of 2.95M,
/// a body parsed as nothing ran an empty `main`), so any parse error fails the build, as rustc's does.
pub(crate) fn syntax_errors(ex: &Expander) -> Result<(), String> {
    // An expanded `compile_error!` fails the build (a proc macro's way of reporting an error, too).
    if let Some(d) = ex.diags.iter().find(|d| d.msg.starts_with("compile_error!: ")) {
        let at = match (d.node as usize) < ex.arena.len() {
            true => ex.locate(ex.arena.tok_lo[d.node as usize] as usize),
            false => None,
        };
        let at = at.map_or(String::new(), |(path, line, col)| format!(" at {}:{line}:{col}", path.display()));
        let n = ex.diags.iter().filter(|d| d.msg.starts_with("compile_error!: ")).count();
        return Err(more(format!("{}{at}", &d.msg["compile_error!: ".len()..]), n));
    }
    let Some(e) = ex.syntax_errors.first() else { return Ok(()) };
    let at = |tok: usize| match ex.locate(tok) {
        Some((path, line, col)) => format!(" at {}:{line}:{col}", path.display()),
        None => String::new(),
    };
    // Every error, with where its own token came from (a macro output's token has its span's place).
    if concorde_cpu::trace::front("errors") {
        for e in &ex.syntax_errors {
            let call = if e.call != concorde_expand::arena::NONE {
                at(ex.arena.tok_lo[e.call as usize] as usize)
            } else {
                String::new()
            };
            eprintln!("syntax error: {}; token{}; call{call}", e.message, at(e.token as usize));
        }
    }
    let first = match e.call {
        // An output's tokens are the macro's: name the call.
        c if c != concorde_expand::arena::NONE => {
            format!("parse error in a macro's output: {}{}", e.message, at(ex.arena.tok_lo[c as usize] as usize))
        }
        // A proc macro's error (its panic, an error it emitted, the host's failure): not a parse error.
        _ if e.message.starts_with("error: ") => format!("{}{}", &e.message[7..], at(e.token as usize)),
        _ => format!("parse error: {}{}", e.message, at(e.token as usize)),
    };
    Err(more(first, ex.syntax_errors.len()))
}

pub(crate) fn more(first: String, n: usize) -> String {
    if n > 1 { format!("{first} (and {} more)", n - 1) } else { first }
}

/// Whether syntax context `c` carries any opaque (`TRANSP_OPAQUE`) mark (`macro` 2.0 or proc-macro `Span::def_site()`).
fn has_opaque_mark(ex: &Expander, mut c: u32) -> bool {
    for _ in 0..256 {
        if c == 0 {
            return false;
        }
        let Some(d) = ex.hyg.ctx.get(c as usize) else {
            return false;
        };
        if d.transp == concorde_expand::hygiene::TRANSP_OPAQUE {
            return true;
        }
        if d.parent >= c {
            return false;
        }
        c = d.parent;
    }
    false
}

/// Rejects duplicate item definitions in the same container and namespace (rustc E0428) across non-std crates.
/// Zero cost on std-only runs (`first_crate == crates.len()`) and O(1) when `status[st::DUPLICATES] == 0`.
pub(crate) fn duplicate_defs(
    ex: &Expander,
    map: &crate::adapt::CrateMap,
    staged: &crate::inputs::Staged,
    resolved: &concorde_resolve::Resolved,
) -> Result<(), String> {
    let std_n = concorde_load::graph::STD_GRAPH.len() as u32;
    let first_crate =
        map.to_load.iter().position(|&ld_c| ld_c >= std_n).map_or(staged.crates.len() as u32, |i| i as u32);
    let arena = staged.arena();
    let hyg = staged.resolve_input().hygiene;
    let aux = staged.aux.as_slice();
    let raw = resolved.duplicate_defs(&arena, hyg, Some(aux), first_crate);
    if raw.is_empty() {
        return Ok(());
    }
    let tok_ctx = staged.tok_ctx.as_slice();
    let dups: Vec<_> = raw
        .into_iter()
        .filter(|d| {
            let c1 = tok_ctx.get(d.first_tok as usize).copied().unwrap_or(0);
            let c2 = tok_ctx.get(d.dup_tok as usize).copied().unwrap_or(0);
            c1 == c2 || !(has_opaque_mark(ex, c1) || has_opaque_mark(ex, c2))
        })
        .collect();
    if dups.is_empty() {
        return Ok(());
    }
    let fmt_one = |d: &concorde_resolve::DuplicateDef| {
        let name = String::from_utf8_lossy(ex.syms.text(&ex.src, d.name));
        let ns = concorde_resolve::Resolved::ns_name(d.ns);
        let at = ex
            .locate(d.dup_tok as usize)
            .map_or(String::new(), |(p, l, c)| format!(" at {}:{l}:{c}", p.display()));
        let prev = ex
            .locate(d.first_tok as usize)
            .map_or(String::new(), |(p, l, c)| format!(" (previous definition at {}:{l}:{c})", p.display()));
        format!("[E0428] the name `{name}` is defined multiple times in the {ns} namespace{at}{prev}")
    };
    if concorde_cpu::trace::front("errors") {
        for d in &dups {
            eprintln!("{}", fmt_one(d));
        }
    }
    Err(more(fmt_one(&dups[0]), dups.len()))
}
