//! Type alias `impl Trait` (`type LazyResolve = impl FnOnce() -> Capture + Send;`, defined by the fn that carries
//! `#[define_opaque(LazyResolve)]`): a CPU post-pass over the collected tables, like `synth`. The header lowering gives
//! each `impl Trait` leaf of the alias's type an `ERROR(impl-trait)` type, and every use of the alias in a header
//! (a field type, a fn signature) the alias's type with those leaves. Here each leaf becomes an opaque def whose parent
//! is the defining fn (as a return-position `impl Trait` of it: `opaque_body` opens it inside that body, the solver
//! knows it through its bounds elsewhere, lowering reveals it through that body's return type), and the leaves are
//! replaced in the alias's type and in the types of the defs that name the alias.
//!
//! Scope: an alias and a defining fn without type or const parameters (lifetimes are erased), defined in the alias's
//! module, the two of std (`backtrace::helper::LazyResolve`, `sys::paths::unix::SplitPaths`). Others keep the error.

use super::synth::{PathRes, bound_rows, impl_nodes, new_opaque_def_named, replace_in_order};
use crate::ast::NONE;
use crate::facts::Facts;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{dk, res};
use concorde_syntax::ast as k;
use concorde_ty::consts::{err, pk as ppk, tk, ty};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

/// A type alias with `impl Trait` leaves.
pub struct Tait {
    pub alias: u32,
    /// Its outermost `TY_IMPL` nodes, in pre-order (the order of the error leaves in its type).
    pub leaves: Vec<u32>,
    /// The fn whose `#[define_opaque(..)]` names it (`NONE`: none found).
    pub definer: u32,
}

/// The aliases and, per def that names one in its header, the path nodes naming them (pre-order); a scan of the arena,
/// the resolver's header paths and the tokens around the defining fns, so it can run before the tables exist.
pub type Sites = (Vec<Tait>, Vec<(u32, Vec<u32>)>);

pub fn tait_sites(dump: &Dump<'_>) -> Sites {
    let mut taits = vec![];
    for def in &dump.defs {
        if def.kind != dk::TY_ALIAS || def.node == NONE {
            continue;
        }
        let mut leaves = vec![];
        impl_nodes(dump, def.node, &mut leaves);
        if leaves.is_empty() {
            continue;
        }
        let name = dump.sym(def.name);
        let definer = dump
            .defs
            .iter()
            .filter(|f| matches!(f.kind, dk::FN | dk::ASSOC_FN) && f.parent == def.parent && f.node != NONE)
            .find(|f| defines(dump, f.node, &name))
            .map_or(NONE, |f| f.id);
        taits.push(Tait { alias: def.id, leaves, definer });
    }
    if taits.is_empty() {
        return (taits, vec![]);
    }
    let r = dump.r;
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let (pnode, pres) = (&r.pnode.as_slice()[..n_paths], &r.pres.as_slice()[..n_paths]);
    let parent = dump.c.parsed.ast.parent.as_slice();
    let mut users: Vec<(u32, u32)> = vec![];
    for (j, &rs) in pres.iter().enumerate() {
        if res::class(rs) != res::DEF || !taits.iter().any(|t| t.alias == res::payload(rs)) {
            continue;
        }
        // Up to the def whose header holds the path: not through a body, nor an `impl Trait` (its bounds are
        // predicate rows), and in a fn only from its parameters or return type.
        let (mut n, mut below) = (pnode[j], NONE);
        for _ in 0..256 {
            if n == NONE {
                break;
            }
            if matches!(dump.kind(n), k::E_BLOCK | k::TY_IMPL | k::WHERE | k::GENERICS) {
                n = NONE;
                break;
            }
            if let Some(d) = dump.def_of(n).filter(|_| n != pnode[j]) {
                let kd = dump.defs[d as usize].kind;
                let ok = match kd {
                    dk::FN | dk::ASSOC_FN => {
                        below != NONE
                            && (dump.kind(below) == k::PARAMS
                                || (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(below)))
                    }
                    dk::FIELD | dk::TY_ALIAS | dk::CONST | dk::STATIC | dk::ASSOC_CONST => true,
                    _ => false,
                };
                if ok {
                    users.push((d, pnode[j]));
                }
                n = NONE;
                break;
            }
            below = n;
            n = parent[n as usize];
        }
        let _ = n;
    }
    users.sort_unstable();
    users.dedup();
    let mut grouped: Vec<(u32, Vec<u32>)> = vec![];
    for (d, p) in users {
        match grouped.last_mut() {
            Some((x, v)) if *x == d => v.push(p),
            _ => grouped.push((d, vec![p])),
        }
    }
    (taits, grouped)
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
    let (taits, users) = sites;
    if taits.is_empty() {
        return;
    }
    let n_paths = r.n(concorde_resolve::consts::slot::PATHS);
    let paths = PathRes { nodes: &r.pnode.as_slice()[..n_paths], res: &r.pres.as_slice()[..n_paths] };
    let fn_once_output = f.lookup("core::ops::function::FnOnce::Output");
    let leaf = ty::ERR0 + err::IMPL_TRAIT;
    // Per alias: its opaque types in leaf order (`None`: left alone).
    let mut ops: Vec<(u32, Option<Vec<u32>>)> = vec![];
    for t in taits {
        let supported = t.definer != NONE
            && w.gen_total[t.alias as usize] == 0
            && w.gen_total[t.definer as usize] == 0
            && w.ty_of[t.alias as usize] != 0;
        if !supported {
            ops.push((t.alias, None));
            continue;
        }
        let mut v = vec![];
        for (j, &im) in t.leaves.iter().enumerate() {
            let od = new_opaque_def_named(f, w, t.definer, t.alias, j, im, vec![]);
            let o = tcx.mk_list_ty(tk::ALIAS_OPAQUE, od, &[]);
            let rows = bound_rows(dump, &paths, w, tcx, im, o, fn_once_output, ppk::TAG_PRED, 0);
            w.pred_first[od as usize] = w.preds.len() as u32;
            w.pred_count[od as usize] = rows.len() as u32;
            w.preds.extend(rows);
            v.push(o);
        }
        let mut next = 0;
        w.ty_of[t.alias as usize] = replace_in_order(tcx, w.ty_of[t.alias as usize], leaf, &v, &mut next);
        ops.push((t.alias, Some(v)));
    }
    for (d, nodes) in users {
        let d = *d;
        let ty = w.ty_of[d as usize];
        if ty == 0 || tcx.flags(ty) & concorde_ty::consts::tf::HAS_ERROR == 0 {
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
            let alias = p.and_then(|p| paths.get(p)).map(res::payload);
            match alias.and_then(|a| ops.iter().find(|(x, _)| *x == a)) {
                Some((_, Some(v))) => repl.extend_from_slice(v),
                Some((_, None)) => {
                    let n = taits.iter().find(|t| Some(t.alias) == alias).map_or(0, |t| t.leaves.len());
                    repl.extend(std::iter::repeat_n(leaf, n));
                }
                None => repl.push(leaf),
            }
        }
        let mut next = 0;
        w.ty_of[d as usize] = replace_in_order(tcx, ty, leaf, &repl, &mut next);
    }
}
