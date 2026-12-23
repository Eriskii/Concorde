//! The program's entry point (`lower_all`): the user crate's `main`, as rustc finds it.

use crate::cx::Cx;
use concorde_resolve::consts::dk;

/// The fn `name` declared at the user crate's root (rustc's entry point is the root module's `main`, not one of a
/// nested module or an impl that happens to come first).
pub(super) fn user_fn(cx: &Cx, name: &str) -> Option<u32> {
    let at_root = |d: u32| {
        let p = cx.w.parent(d);
        cx.w.kind(p) == dk::MOD && cx.w.parent(p) == u32::MAX
    };
    (0..cx.w.defs.len() as u32).find(|&d| {
        cx.w.kind(d) == dk::FN
            && cx.f.krate.get(d as usize) == Some(&cx.user_krate)
            && cx.name_str(d) == name
            && at_root(d)
    })
}

/// The user crate's fn with a live `#[rustc_main]`, rustc's entry point before any `main` (`rustc_passes::entry`): the
/// test harness's (`concorde_expand`'s `expand_test_harness`, which also removes the crate's own under `--test`).
pub(super) fn rustc_main(cx: &Cx) -> Option<u32> {
    let prov = cx.prov_ref();
    let a = &prov.ex.arena;
    (0..cx.w.defs.len() as u32).find(|&d| {
        cx.w.kind(d) == dk::FN && cx.f.krate.get(d as usize) == Some(&cx.user_krate) && {
            let node = cx.w.defs[d as usize].node;
            let tl = prov.refs.corpus.parsed.ast.tok_lo.as_slice()[node as usize];
            prov.src.fn_by_tok.get(&tl).is_some_and(|&f| {
                a.children(f as usize).any(|c| {
                    a.kind(c) == concorde_syntax::ast::ATTR
                        && cx.f.syms.get(a.payload[c] as usize).is_some_and(|s| s == "rustc_main")
                        && !prov.ex.is_dead(c)
                })
            })
        }
    })
}

/// The fn a `use` at the user crate's root brings in as `main` (`use foo::bar as main;`): a path from the crate root
/// (`crate::`, `self::` or, at the root, none), found by its def path. Globs and re-exports are not followed.
pub(super) fn imported_main(cx: &Cx) -> Option<u32> {
    use concorde_syntax::ast as k;
    let prov = cx.prov_ref();
    let user = |d: u32| cx.f.krate.get(d as usize) == Some(&cx.user_krate);
    let root =
        (0..cx.w.defs.len() as u32).find(|&d| cx.w.kind(d) == dk::MOD && cx.w.parent(d) == u32::MAX && user(d))?;
    let krate = cx.path(root);
    let ast = &prov.refs.corpus.parsed.ast;
    let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let kind = |i: usize| k::kind_of(head[i]);
    let children = |i: usize| {
        let mut out = vec![];
        let mut c = i + 1;
        while c < i + size[i] as usize && c < ast.n_nodes {
            out.push(c);
            c += size[c].max(1) as usize;
        }
        out
    };
    let sym = |s: u32| cx.f.syms.get(s as usize).cloned().unwrap_or_default();
    let node = cx.w.defs[root as usize].node as usize;
    if node >= ast.n_nodes {
        return None;
    }
    // Use trees, depth first with their prefixes: `(path, name)` of every leaf.
    let mut leaves: Vec<(Vec<String>, String)> = vec![];
    let mut stack: Vec<(usize, Vec<String>)> = vec![];
    for u in children(node).into_iter().filter(|&c| kind(c) == k::USE) {
        stack.extend(children(u).into_iter().filter(|&c| kind(c) == k::USE_TREE).map(|t| (t, vec![])));
    }
    while let Some((t, mut prefix)) = stack.pop() {
        let flags = head[t] >> 16;
        let kids = children(t);
        prefix.extend(kids.iter().filter(|&&c| kind(c) == k::PATH_SEG).map(|&c| sym(payload[c])));
        if flags & k::F_GROUP != 0 {
            stack.extend(kids.into_iter().filter(|&c| kind(c) == k::USE_TREE).map(|c| (c, prefix.clone())));
        } else if flags & k::F_GLOB == 0 && !prefix.is_empty() {
            let name =
                if payload[t] != u32::MAX { sym(payload[t]) } else { prefix.last().cloned().unwrap_or_default() };
            leaves.push((prefix, name));
        }
    }
    // A path may also start at one of the crate's libraries (`pub use lib::f as main;`): by its extern name.
    let specs = &prov.refs.corpus.specs;
    let deps = specs.get(cx.user_krate as usize).map_or(&[][..], |s| &s.deps[..]);
    leaves.into_iter().filter(|l| l.1 == "main").find_map(|(path, _)| {
        let segs: Vec<&str> = path.iter().map(String::as_str).skip_while(|s| matches!(*s, "crate" | "self")).collect();
        let mut fulls = vec![format!("{krate}::{}", segs.join("::"))];
        if let Some((_, lib)) = deps.iter().find(|d| Some(&d.0.as_str()) == segs.first())
            && let Some(s) = specs.get(*lib)
        {
            fulls.push(format!("{}::{}", s.name, segs[1..].join("::")));
        }
        fulls.iter().find_map(|full| cx.f.paths.find(full).find(|&d| cx.w.kind(d) == dk::FN && cx.in_user_crates(d)))
    })
}
