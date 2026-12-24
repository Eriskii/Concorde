//! The program's entry point (`lower_all`): the user crate's `main`, as rustc finds it.

use crate::cx::Cx;
use concorde_resolve::consts::dk;

/// Checks `#[panic_handler]` (when `want_ph`) and live `#[rustc_main]` (when `want_rustc_main`) for fn `d` in a
/// single `fn_by_tok` lookup and single arena child walk, populating `Shared::attrs`'s `ab::ARENA` cache at the same
/// time so subsequent shard lowering avoids repeating the `fn_by_tok` lookup.
#[inline]
pub(super) fn fn_entry_and_panic_attrs(cx: &Cx, d: u32, want_ph: bool, want_rustc_main: bool) -> (bool, bool) {
    use crate::shared::ab;
    if !want_ph && !want_rustc_main {
        return (false, false);
    }
    if !want_rustc_main {
        return (cx.has_attr(d, "panic_handler"), false);
    }
    let prov = cx.prov_ref();
    let a = &prov.ex.arena;
    let node = cx.w.defs[d as usize].node;
    let tl = prov.refs.corpus.parsed.ast.tok_lo.as_slice()[node as usize];
    let Some(&f) = prov.src.fn_by_tok.get(&tl) else {
        let _ = cx.sh.attr_bits(d, ab::ARENA, || 0);
        return (false, false);
    };
    let mut arena_v = 0u32;
    let mut is_rm = false;
    for c in a.children(f as usize) {
        if a.kind(c) == concorde_syntax::ast::ATTR
            && let Some(s) = cx.f.syms.get(a.payload[c] as usize)
        {
            if let Some(b) = ab::arena(s) {
                arena_v |= b;
            }
            if !is_rm && s == "rustc_main" && !prov.ex.is_dead(c) {
                is_rm = true;
            }
        }
    }
    let _ = cx.sh.attr_bits(d, ab::ARENA, || arena_v);
    (want_ph && (arena_v & ab::PANIC_HANDLER) != 0, is_rm)
}

/// The fn a `use` at the user crate's root module `root` brings in as `main` (`use foo::bar as main;`): a path from
/// the crate root (`crate::`, `self::` or, at the root, none), found by its def path. Globs and re-exports are not
/// followed.
pub(super) fn imported_main(cx: &Cx, root: u32) -> Option<u32> {
    use concorde_syntax::ast as k;
    let prov = cx.prov_ref();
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
