//! Type alias `impl Trait` (`type LazyResolve = impl FnOnce() -> Capture + Send;`, `type Erased<T> = ErasedData<impl
//! Copy>;`) and associated-type `impl Trait` (`impl IntoIterator for Foo { type IntoIter = impl Iterator<...>; }`): a
//! CPU post-pass over the collected tables, like `synth`. The header lowering gives each `impl Trait` leaf an
//! `ERROR(impl-trait)` type, and every use of the alias in a header or `where`-clause the alias's type with those
//! leaves. Here each leaf becomes an opaque def whose parent is the primary defining fn (`opaque_body` opens it inside
//! defining bodies, the solver knows it through its bounds elsewhere, lowering reveals it), and the leaves are
//! replaced in the alias's type and in the headers/`where`-clauses of the defs that name the alias.

use super::synth::{PathRes, bound_rows, impl_nodes, new_opaque_def_named, replace_in_order};
use crate::ast::NONE;
use crate::facts::Facts;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{dk, res};
use concorde_syntax::ast as k;
use concorde_ty::consts::{CONST_TAG, UNSET, err, pk as ppk, tf, tk, ty};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

/// A type alias or impl associated type with `impl Trait` leaves.
pub struct Tait {
    pub alias: u32,
    /// Its outermost `TY_IMPL` nodes, in pre-order (the order of the error leaves in its type).
    pub leaves: Vec<u32>,
    /// The primary defining fn (`w.parent(od)`): prefers one whose return type names the alias (or the sibling
    /// `ASSOC_FN` for an ATPIT). `NONE` if none found.
    pub definer: u32,
    /// All fns carrying `#[define_opaque(Alias)]` (or the sibling `ASSOC_FN` for an ATPIT).
    pub definers: Vec<u32>,
    /// True for an associated-type `impl Trait` (`dk::ASSOC_TY` inside `dk::IMPL`).
    pub is_assoc: bool,
}

/// The aliases, per-def header `w.ty_of` users, and per-def `where`/generic predicate users; a scan of the arena, the
/// resolver's header paths and the tokens around the defining fns, so it can run before the tables exist.
pub type Sites = (Vec<Tait>, Vec<(u32, Vec<u32>)>, Vec<(u32, Vec<u32>)>);

pub fn tait_sites(dump: &Dump<'_>) -> Sites {
    let r = dump.r;
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let (pnode, pres) = (&r.pnode.as_slice()[..n_paths], &r.pres.as_slice()[..n_paths]);
    let paths = PathRes { nodes: pnode, res: pres };
    let parent = dump.c.parsed.ast.parent.as_slice();
    let size = dump.c.parsed.ast.size.as_slice();

    let mut taits = vec![];
    for def in &dump.defs {
        if def.node == NONE {
            continue;
        }
        if def.kind == dk::TY_ALIAS {
            let mut leaves = vec![];
            impl_nodes(dump, def.node, &mut leaves);
            if leaves.is_empty() {
                continue;
            }
            let name = dump.sym(def.name);
            let definers: Vec<u32> = dump
                .defs
                .iter()
                .filter(|f| {
                    matches!(f.kind, dk::FN | dk::ASSOC_FN)
                        && f.node != NONE
                        && (f.parent == def.parent
                            || (f.parent != NONE
                                && dump.defs[f.parent as usize].kind == dk::IMPL
                                && dump.defs[f.parent as usize].parent == def.parent))
                })
                .filter(|f| defines(dump, f.node, &name))
                .map(|f| f.id)
                .collect();
            // Prefer a definer whose return type directly mentions `def.id` (e.g. `erase_val<T> -> Erased<T>` over
            // `restore_val<T>(erased_value: Erased<T>) -> T`) so lowering reveals from its return type.
            let definer = definers
                .iter()
                .copied()
                .find(|&fid| fn_ret_mentions_def(dump, &paths, size, dump.defs[fid as usize].node, def.id))
                .or_else(|| definers.first().copied())
                .unwrap_or(NONE);
            taits.push(Tait { alias: def.id, leaves, definer, definers, is_assoc: false });
        } else if def.kind == dk::ASSOC_TY
            && def.parent != NONE
            && dump.defs[def.parent as usize].kind == dk::IMPL
        {
            let mut leaves = vec![];
            impl_nodes(dump, def.node, &mut leaves);
            if leaves.is_empty() {
                continue;
            }
            let sibs: Vec<u32> = dump
                .defs
                .iter()
                .filter(|f| f.kind == dk::ASSOC_FN && f.parent == def.parent && f.node != NONE)
                .map(|f| f.id)
                .collect();
            let definer = sibs
                .iter()
                .copied()
                .find(|&fid| fn_ret_mentions_sym(dump, size, dump.defs[fid as usize].node, def.name))
                .or_else(|| sibs.first().copied())
                .unwrap_or(NONE);
            let definers = if definer != NONE { vec![definer] } else { vec![] };
            taits.push(Tait { alias: def.id, leaves, definer, definers, is_assoc: true });
        }
    }
    if taits.is_empty() {
        return (taits, vec![], vec![]);
    }
    let has_ty_alias = taits.iter().any(|t| !t.is_assoc);
    if !has_ty_alias {
        return (taits, vec![], vec![]);
    }
    let mut users: Vec<(u32, u32)> = vec![];
    let mut pred_users: Vec<(u32, u32)> = vec![];
    for (j, &rs) in pres.iter().enumerate() {
        if res::class(rs) != res::DEF || !taits.iter().any(|t| !t.is_assoc && t.alias == res::payload(rs)) {
            continue;
        }
        // Up to the def whose header or `where`/generics clause holds the path (not through a body or `impl Trait`).
        let (mut n, mut below, mut in_preds) = (pnode[j], NONE, false);
        for _ in 0..256 {
            if n == NONE {
                break;
            }
            let nk = dump.kind(n);
            if matches!(nk, k::E_BLOCK | k::TY_IMPL) {
                break;
            }
            if matches!(nk, k::WHERE | k::GENERICS) {
                in_preds = true;
            }
            if let Some(d) = dump.def_of(n).filter(|_| n != pnode[j]) {
                let kd = dump.defs[d as usize].kind;
                if in_preds {
                    if matches!(kd, dk::FN | dk::ASSOC_FN | dk::STRUCT | dk::ENUM | dk::UNION | dk::TRAIT | dk::IMPL | dk::TY_ALIAS | dk::ASSOC_TY) {
                        pred_users.push((d, pnode[j]));
                    }
                } else {
                    let ok = match kd {
                        dk::FN | dk::ASSOC_FN => {
                            below != NONE
                                && (dump.kind(below) == k::PARAMS
                                    || (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(below)))
                        }
                        dk::FIELD | dk::TY_ALIAS | dk::ASSOC_TY | dk::IMPL | dk::CONST | dk::STATIC | dk::ASSOC_CONST => {
                            true
                        }
                        _ => false,
                    };
                    if ok {
                        users.push((d, pnode[j]));
                    }
                }
                break;
            }
            below = n;
            n = parent[n as usize];
        }
    }
    let group = |mut raw: Vec<(u32, u32)>| {
        raw.sort_unstable();
        raw.dedup();
        let mut grouped: Vec<(u32, Vec<u32>)> = vec![];
        for (d, p) in raw {
            match grouped.last_mut() {
                Some((x, v)) if *x == d => v.push(p),
                _ => grouped.push((d, vec![p])),
            }
        }
        grouped
    };
    (taits, group(users), group(pred_users))
}

/// Whether `fn_node`'s return type AST subtree contains a path resolving to `target_def`.
fn fn_ret_mentions_def(dump: &Dump<'_>, paths: &PathRes<'_>, size: &[u32], fn_node: u32, target_def: u32) -> bool {
    let Some(ret_ty) = dump.children(fn_node).into_iter().find(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c)))
    else {
        return false;
    };
    let end = ret_ty + size[ret_ty as usize];
    (ret_ty..end).any(|n| paths.get(n).is_some_and(|rs| res::class(rs) == res::DEF && res::payload(rs) == target_def))
}

/// Whether `fn_node`'s return type AST subtree contains a `PATH_SEG` with symbol `sym` (e.g. `Self::IntoIter`).
fn fn_ret_mentions_sym(dump: &Dump<'_>, size: &[u32], fn_node: u32, sym: u32) -> bool {
    let Some(ret_ty) = dump.children(fn_node).into_iter().find(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c)))
    else {
        return false;
    };
    let end = ret_ty + size[ret_ty as usize];
    (ret_ty..end).any(|n| dump.kind(n) == k::PATH_SEG && dump.payload(n) == sym)
}

/// Generic arguments written on a TAIT path node `p` (e.g. `[Value<'tcx>]` on `Erased<Value<'tcx>>`), padded to `n`.
fn tait_path_args(dump: &Dump<'_>, p: u32, n: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    if let Some(seg) = dump.children(p).into_iter().rev().find(|&c| dump.kind(c) == k::PATH_SEG)
        && dump.flags(seg) & k::F_ANGLE != 0
    {
        for c in dump.children(seg) {
            let kd = dump.kind(c);
            if (k::TY_PATH..=k::TY_TYPEOF).contains(&kd) {
                out.push(dump.out_of(c).unwrap_or(ty::ERROR));
            } else if kd == k::CONST_ARG {
                out.push(dump.out_of(c).map_or(UNSET, |x| x | CONST_TAG));
            }
        }
    }
    out.resize(n, ty::ERROR);
    out.truncate(n);
    out
}

/// Whether the item at `node` carries `#[define_opaque(.., name, ..)]` (the last segment of a listed path).
fn defines(dump: &Dump<'_>, node: u32, name: &str) -> bool {
    super::facts_build::outer_attrs(&dump.c.parsed, node).iter().any(|toks| {
        toks.get(1).is_some_and(|x| x == "define_opaque") && {
            // `[ define_opaque ( a :: B , C ) ]`: a name followed by `,` or the closing `)`.
            toks.windows(2).any(|w| w[0] == name && (w[1] == "," || w[1] == ")"))
        }
    })
}

/// Makes the opaque defs and replaces the leaves (in the serial tail, before the constructor signatures read the
/// field types).
pub fn define_taits(dump: &Dump<'_>, r: &Resolved, f: &mut Facts, w: &mut World, tcx: &mut Tcx, sites: &Sites) {
    let (taits, users, pred_users) = sites;
    if taits.is_empty() {
        return;
    }
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let paths = PathRes { nodes: &r.pnode.as_slice()[..n_paths], res: &r.pres.as_slice()[..n_paths] };
    let fn_once_output = f.lookup("core::ops::function::FnOnce::Output");
    let leaf = ty::ERR0 + err::IMPL_TRAIT;
    // Per alias: `Some((n_alias_gens, opaque_defs))` in leaf order, or `None` if left alone.
    let mut ops: Vec<(u32, Option<(usize, Vec<u32>)>)> = vec![];
    for t in taits {
        let n_alias = w.gen_total[t.alias as usize];
        let supported = t.definer != NONE
            && w.ty_of[t.alias as usize] != 0
            && (n_alias == 0 || n_alias == w.gen_total[t.definer as usize]);
        if !supported {
            ops.push((t.alias, None));
            continue;
        }
        let ident: Vec<u32> = (0..n_alias).map(|i| tcx.mk(tk::PARAM, i, 0)).collect();
        let mut ods = vec![];
        let mut tys = vec![];
        for (j, &im) in t.leaves.iter().enumerate() {
            let od = new_opaque_def_named(f, w, t.definer, t.alias, j, im, vec![]);
            w.gen_total[od as usize] = n_alias;
            f.gen_total[od as usize] = n_alias;
            let o = tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &ident);
            let rows = bound_rows(dump, &paths, w, tcx, im, o, fn_once_output, ppk::TAG_PRED, 0, true);
            w.pred_first[od as usize] = w.preds.len() as u32;
            w.pred_count[od as usize] = rows.len() as u32;
            w.preds.extend(rows);
            for &definer in &t.definers {
                f.tait_definers.entry(definer).or_default().push(od);
            }
            ods.push(od);
            tys.push(o);
        }
        let mut next = 0;
        w.ty_of[t.alias as usize] = replace_in_order(tcx, w.ty_of[t.alias as usize], &tys, &mut next);
        ops.push((t.alias, Some((n_alias as usize, ods))));
    }
    let instantiate = |tcx: &mut Tcx, p: u32, alias: u32, repl: &mut Vec<u32>| {
        match ops.iter().find(|(x, _)| *x == alias) {
            Some((_, Some((n_alias, ods)))) => {
                if *n_alias == 0 {
                    for &od in ods {
                        repl.push(tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &[]));
                    }
                } else {
                    let args = tait_path_args(dump, p, *n_alias);
                    for &od in ods {
                        repl.push(tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &args));
                    }
                }
            }
            Some((_, None)) => {
                let n = taits.iter().find(|t| t.alias == alias).map_or(0, |t| t.leaves.len());
                repl.extend(std::iter::repeat_n(leaf, n));
            }
            None => repl.push(leaf),
        }
    };
    for (d, nodes) in users {
        let d = *d;
        let ty = w.ty_of[d as usize];
        if ty == 0 || tcx.flags(ty) & tf::HAS_ERROR == 0 {
            continue;
        }
        // The error leaves of the def's type in pre-order: an `impl Trait` of a fn's signature (`synth` replaces it
        // later: kept) and the leaves of each alias named.
        let mut src: Vec<(u32, Option<u32>)> = nodes.iter().map(|&n| (n, Some(n))).collect();
        if matches!(w.kind(d), dk::FN | dk::ASSOC_FN) {
            let node = dump.defs[d as usize].node;
            let mut own = vec![];
            for c in dump.children(node) {
                if dump.kind(c) == k::PARAMS || (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c)) {
                    if dump.kind(c) == k::TY_IMPL {
                        own.push(c);
                    } else {
                        impl_nodes(dump, c, &mut own);
                    }
                }
            }
            src.extend(own.into_iter().map(|n| (n, None)));
            src.sort_unstable();
        }
        let mut repl = vec![];
        for (_, p) in src {
            match p.and_then(|pn| paths.get(pn).map(|rs| (pn, res::payload(rs)))) {
                Some((pn, alias)) => instantiate(tcx, pn, alias, &mut repl),
                None => repl.push(leaf),
            }
        }
        let mut next = 0;
        w.ty_of[d as usize] = replace_in_order(tcx, ty, &repl, &mut next);
    }
    // Replace TAIT `ERROR(impl-trait)` leaves inside `where` / generic-param predicates (`C: QueryCache<Value = Erased<V>>`).
    for (d, nodes) in pred_users {
        let d = *d;
        let (first, count) = (w.pred_first[d as usize] as usize, w.pred_count[d as usize] as usize);
        if count == 0 {
            continue;
        }
        let mut src: Vec<(u32, Option<u32>)> = nodes.iter().map(|&n| (n, Some(n))).collect();
        let node = dump.defs[d as usize].node;
        if node != NONE {
            let mut own = vec![];
            for c in dump.children(node) {
                if matches!(dump.kind(c), k::WHERE | k::GENERICS) {
                    impl_nodes(dump, c, &mut own);
                }
            }
            src.extend(own.into_iter().map(|n| (n, None)));
            src.sort_unstable();
        }
        let mut repl = vec![];
        for (_, p) in src {
            match p.and_then(|pn| paths.get(pn).map(|rs| (pn, res::payload(rs)))) {
                Some((pn, alias)) => instantiate(tcx, pn, alias, &mut repl),
                None => repl.push(leaf),
            }
        }
        let mut next = 0;
        for idx in first..first + count {
            let mut pr = w.preds[idx];
            if pr.neg {
                continue;
            }
            match pr.kind {
                ppk::TRAIT if pr.a != 0 => {
                    let list = tcx.list(pr.a).to_vec();
                    let mut changed = false;
                    let mut new_list = Vec::with_capacity(list.len());
                    for x in list {
                        if x & CONST_TAG == 0 && tcx.arg_flags(x) & tf::HAS_ERROR != 0 {
                            let nx = replace_in_order(tcx, x, &repl, &mut next);
                            changed |= nx != x;
                            new_list.push(nx);
                        } else {
                            new_list.push(x);
                        }
                    }
                    if changed {
                        pr.a = tcx.intern_list(&new_list);
                        w.preds[idx] = pr;
                    }
                }
                ppk::PROJ => {
                    let mut changed = false;
                    if pr.a != 0 && tcx.arg_flags(pr.a) & tf::HAS_ERROR != 0 {
                        let na = replace_in_order(tcx, pr.a, &repl, &mut next);
                        changed |= na != pr.a;
                        pr.a = na;
                    }
                    if pr.b != 0 && pr.b & CONST_TAG == 0 && tcx.arg_flags(pr.b) & tf::HAS_ERROR != 0 {
                        let nb = replace_in_order(tcx, pr.b, &repl, &mut next);
                        changed |= nb != pr.b;
                        pr.b = nb;
                    }
                    if changed {
                        w.preds[idx] = pr;
                    }
                }
                _ => {}
            }
        }
    }
}
